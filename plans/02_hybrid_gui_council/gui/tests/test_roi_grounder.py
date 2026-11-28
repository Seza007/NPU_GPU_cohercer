"""Offline unit and 50-case synthetic parity tests for Playbook F1 (gui/roi_grounder.py).

Python 3.14 stdlib only. Zero live screen capture, zero desktop input, zero network calls.
"""
from __future__ import annotations

from dataclasses import FrozenInstanceError
import unittest

from common.gui_schemas import GuiAction, SchemaError
from common.schemas import OutboundRequest
from gui.capture import CapturedFrame, ScreenCapture, compute_roi_box
from gui.roi_grounder import (
    TwoStageResult,
    TwoStageRoiGrounder,
    scale_overview_to_screen,
)
from parity.dataset import build_synthetic_dataset
from parity.scorer import score_click_parity


class ScaleOverviewToScreenTests(unittest.TestCase):
    def test_corners_center_and_edges(self) -> None:
        # Top-left corner
        self.assertEqual(scale_overview_to_screen(0, 0), (0, 0))
        # Center of 1280x720 -> center of 1920x1080
        self.assertEqual(scale_overview_to_screen(640, 360), (960, 540))
        # Bottom-right in-bounds pixel (1279, 719)
        self.assertEqual(scale_overview_to_screen(1279, 719), (1918, 1078))
        # Exact bottom-right boundary (1280, 720) clamps cleanly inside 0..1919 x 0..1079
        self.assertEqual(scale_overview_to_screen(1280, 720), (1919, 1079))

        # Four screen edges
        self.assertEqual(scale_overview_to_screen(0, 360), (0, 540))
        self.assertEqual(scale_overview_to_screen(1280, 360), (1919, 540))
        self.assertEqual(scale_overview_to_screen(640, 0), (960, 0))
        self.assertEqual(scale_overview_to_screen(640, 720), (960, 1079))

    def test_out_of_bounds_clamping_safety(self) -> None:
        self.assertEqual(scale_overview_to_screen(-100, -50), (0, 0))
        self.assertEqual(scale_overview_to_screen(-1, 360), (0, 540))
        self.assertEqual(scale_overview_to_screen(640, -1), (960, 0))
        self.assertEqual(scale_overview_to_screen(5000, 3000), (1919, 1079))
        self.assertEqual(scale_overview_to_screen(1281, 0), (1919, 0))
        self.assertEqual(scale_overview_to_screen(0, 721), (0, 1079))

    def test_custom_resolutions_and_validation(self) -> None:
        self.assertEqual(
            scale_overview_to_screen(
                320,
                180,
                overview_width=640,
                overview_height=360,
                screen_width=1920,
                screen_height=1080,
            ),
            (960, 540),
        )
        with self.assertRaises(ValueError):
            scale_overview_to_screen(True, 0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            scale_overview_to_screen(0, 0, overview_width=0)
        with self.assertRaises(ValueError):
            scale_overview_to_screen(0, 0, screen_height=-10)


class TwoStageRoiGrounderTests(unittest.TestCase):
    def test_visual_token_accounting_and_stamping_for_positional_actions(self) -> None:
        for action_kind in ("click", "double_click", "right_click"):
            with self.subTest(action=action_kind):
                cap = ScreenCapture(backend="mock", width=1920, height=1080)
                seen_modes: list[str] = []

                def vision_fn(frame: CapturedFrame, *, kind: str = action_kind) -> GuiAction:
                    seen_modes.append(frame.stamp.mode)
                    if frame.stamp.mode == "720p_overview":
                        return GuiAction(
                            action=kind,
                            target_label="target_btn",
                            frame_sha256=frame.stamp.frame_sha256,
                            step_id=frame.stamp.step_id,
                            x=640,
                            y=360,
                            reasoning_brief="coarse center",
                        )
                    self.assertEqual(frame.stamp.mode, "roi_crop")
                    self.assertEqual((frame.stamp.width, frame.stamp.height), (480, 480))
                    self.assertEqual(frame.stamp.roi_origin, (720, 300))
                    return GuiAction(
                        action=kind,
                        target_label="target_btn",
                        frame_sha256=frame.stamp.frame_sha256,
                        step_id=frame.stamp.step_id,
                        x=245,
                        y=235,
                        reasoning_brief="refined local center",
                    )

                grounder = TwoStageRoiGrounder(cap, vision_fn)
                res = grounder.ground(window_title="Test App", ocr_text="OK")

                self.assertIsInstance(res, TwoStageResult)
                self.assertEqual(seen_modes, ["720p_overview", "roi_crop"])
                self.assertEqual(res.overview_tokens, 576)
                self.assertEqual(res.roi_tokens, 144)
                self.assertEqual(res.total_visual_tokens, 720)
                self.assertEqual(res.baseline_1080p_tokens, 1296)
                self.assertAlmostEqual(res.token_savings_pct, (1296 - 720) / 1296 * 100.0, places=6)
                self.assertGreater(res.token_savings_pct, 44.0)

                self.assertEqual(res.roi_box, (720, 300, 1200, 780))
                self.assertIsNotNone(res.roi_stamp)
                assert res.roi_stamp is not None
                self.assertEqual(res.overview_stamp.step_id, 1)
                self.assertEqual(res.roi_stamp.step_id, 2)
                self.assertEqual(res.final_action.action, action_kind)
                self.assertEqual((res.final_action.x, res.final_action.y), (965, 535))
                self.assertEqual(res.final_action.frame_sha256, res.roi_stamp.frame_sha256)
                self.assertNotEqual(res.final_action.frame_sha256, res.overview_stamp.frame_sha256)
                self.assertEqual(res.final_action.step_id, res.roi_stamp.step_id)
                self.assertEqual(res.final_action.window_title, "Test App")

                with self.assertRaises(FrozenInstanceError):
                    res.roi_tokens = 0  # type: ignore[misc]

    def test_edge_roi_clamping_near_corners(self) -> None:
        cap = ScreenCapture(backend="mock", width=1920, height=1080)

        def bottom_right_vision(frame: CapturedFrame) -> GuiAction:
            if frame.stamp.mode == "720p_overview":
                return GuiAction(
                    action="click",
                    target_label="corner_item",
                    frame_sha256=frame.stamp.frame_sha256,
                    step_id=frame.stamp.step_id,
                    x=1280,
                    y=720,
                )
            self.assertEqual(frame.stamp.roi_origin, (1440, 600))
            return GuiAction(
                action="click",
                target_label="corner_item",
                frame_sha256=frame.stamp.frame_sha256,
                step_id=frame.stamp.step_id,
                x=470,
                y=470,
            )

        res = TwoStageRoiGrounder(cap, bottom_right_vision).ground()
        self.assertEqual(res.roi_box, (1440, 600, 1920, 1080))
        self.assertEqual((res.final_action.x, res.final_action.y), (1910, 1070))

    def test_non_positional_actions_short_circuit_stage1(self) -> None:
        cases = [
            ("done", {"target_label": "task_complete"}),
            ("wait", {"target_label": "loading_spinner"}),
            ("hotkey", {"target_label": "save_shortcut", "keys": ["ctrl", "s"]}),
            ("type_text", {"target_label": "search_box", "text": "hello world"}),
            ("scroll", {"target_label": "doc_pane", "scroll_dx": 0, "scroll_dy": -3}),
            (
                "escalate_cloud",
                {
                    "target_label": "cloud_help",
                    "escalation": OutboundRequest(
                        problem_class="debugging",
                        abstract_setup="Local build failed on link step.",
                        question="Which linker flag resolves undefined symbol?",
                        constraints=["stdlib only"],
                    ),
                },
            ),
        ]

        for action_name, extra in cases:
            with self.subTest(action=action_name):
                cap = ScreenCapture(backend="mock", width=1920, height=1080)
                calls = 0

                def vision_fn(
                    frame: CapturedFrame,
                    *,
                    name: str = action_name,
                    fields: dict = extra,
                ) -> GuiAction:
                    nonlocal calls
                    calls += 1
                    self.assertEqual(frame.stamp.mode, "720p_overview")
                    return GuiAction(
                        action=name,
                        frame_sha256=frame.stamp.frame_sha256,
                        step_id=frame.stamp.step_id,
                        **fields,
                    )

                res = TwoStageRoiGrounder(cap, vision_fn).ground(window_title="Editor")
                self.assertEqual(calls, 1)
                self.assertEqual(cap.step_id, 1)
                self.assertIsNone(res.roi_stamp)
                self.assertIsNone(res.roi_box)
                self.assertEqual(res.overview_tokens, 576)
                self.assertEqual(res.roi_tokens, 0)
                self.assertEqual(res.total_visual_tokens, 576)
                self.assertEqual(res.baseline_1080p_tokens, 1296)
                self.assertAlmostEqual(
                    res.token_savings_pct, (1296 - 576) / 1296 * 100.0, places=6
                )
                self.assertEqual(res.final_action.action, action_name)
                self.assertEqual(res.final_action.frame_sha256, res.overview_stamp.frame_sha256)
                self.assertEqual(res.final_action.step_id, res.overview_stamp.step_id)

    def test_validation_and_fail_closed_errors(self) -> None:
        cap = ScreenCapture(backend="mock")
        with self.assertRaises(TypeError):
            TwoStageRoiGrounder(cap, "not_callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TwoStageRoiGrounder(cap, lambda _f: None, crop_size=0)  # type: ignore[arg-type, return-value]

        with self.assertRaises(TypeError):
            TwoStageRoiGrounder(cap, lambda _f: "bad").ground()  # type: ignore[arg-type, return-value]

        def stage2_returns_done(frame: CapturedFrame) -> GuiAction:
            if frame.stamp.mode == "720p_overview":
                return GuiAction(
                    action="click",
                    target_label="btn",
                    frame_sha256=frame.stamp.frame_sha256,
                    step_id=frame.stamp.step_id,
                    x=100,
                    y=100,
                )
            return GuiAction(
                action="done",
                target_label="btn",
                frame_sha256=frame.stamp.frame_sha256,
                step_id=frame.stamp.step_id,
            )

        with self.assertRaises(SchemaError):
            TwoStageRoiGrounder(cap, stage2_returns_done).ground()

    def test_end_to_end_50_case_synthetic_parity_dataset(self) -> None:
        cases = build_synthetic_dataset(50)
        self.assertEqual(len(cases), 50)

        cap = ScreenCapture(backend="mock", width=1920, height=1080)
        predictions: dict[str, GuiAction] = {}
        stage1_only_predictions: dict[str, GuiAction] = {}
        total_f1_tokens = 0
        total_baseline_tokens = 0
        small_icon_cases = 0

        for idx, case in enumerate(cases):
            tx, ty = case.center_point()
            if (case.target_box.x2 - case.target_box.x1) <= 24 and (
                case.target_box.y2 - case.target_box.y1
            ) <= 24:
                small_icon_cases += 1

            # Inject realistic coarse 720p jitter (+14, -12 px in 720p => ~+21, -18 px in 1080p)
            # that misses 24x24 icons on Stage 1 alone, yet keeps the target well inside the
            # 480x480 ROI window for Stage 2 precision grounding.
            coarse_ox = max(0, min(round(tx * 1280 / 1920) + 14, 1279))
            coarse_oy = max(0, min(round(ty * 720 / 1080) - 12, 719))
            local_dx = (idx % 5) - 2  # +/-2 px local refinement noise inside 24x24 icon
            local_dy = ((idx // 5) % 5) - 2

            def case_vision_fn(
                frame: CapturedFrame,
                *,
                c=case,
                ox: int = coarse_ox,
                oy: int = coarse_oy,
                target_x: int = tx,
                target_y: int = ty,
                ldx: int = local_dx,
                ldy: int = local_dy,
            ) -> GuiAction:
                if frame.stamp.mode == "720p_overview":
                    return GuiAction(
                        action=c.expected_action,
                        target_label=c.target_label,
                        frame_sha256=frame.stamp.frame_sha256,
                        step_id=frame.stamp.step_id,
                        x=ox,
                        y=oy,
                        window_title=c.window_title,
                    )
                self.assertEqual(frame.stamp.mode, "roi_crop")
                rx = target_x - frame.stamp.roi_origin[0] + ldx
                ry = target_y - frame.stamp.roi_origin[1] + ldy
                return GuiAction(
                    action=c.expected_action,
                    target_label=c.target_label,
                    frame_sha256=frame.stamp.frame_sha256,
                    step_id=frame.stamp.step_id,
                    x=rx,
                    y=ry,
                    window_title=c.window_title,
                )

            grounder = TwoStageRoiGrounder(cap, case_vision_fn)
            res = grounder.ground(window_title=case.window_title, ocr_text=case.prompt)

            # Verify token budget and fresh ROI stamp per case
            self.assertEqual(res.overview_tokens, 576)
            self.assertEqual(res.roi_tokens, 144)
            self.assertEqual(res.total_visual_tokens, 720)
            self.assertEqual(res.baseline_1080p_tokens, 1296)
            self.assertGreater(res.token_savings_pct, 44.0)
            self.assertIsNotNone(res.roi_stamp)
            self.assertIsNotNone(res.roi_box)
            assert res.roi_stamp is not None and res.roi_box is not None

            expected_box = compute_roi_box(
                *scale_overview_to_screen(coarse_ox, coarse_oy),
                width=1920,
                height=1080,
                crop_size=480,
            )
            self.assertEqual(res.roi_box, expected_box)
            self.assertEqual(res.final_action.frame_sha256, res.roi_stamp.frame_sha256)
            self.assertNotEqual(res.final_action.frame_sha256, res.overview_stamp.frame_sha256)
            self.assertEqual(res.final_action.step_id, res.roi_stamp.step_id)
            self.assertEqual(res.roi_stamp.step_id, res.overview_stamp.step_id + 1)

            predictions[case.case_id] = res.final_action
            total_f1_tokens += res.total_visual_tokens
            total_baseline_tokens += res.baseline_1080p_tokens

            # Record unrefined Stage 1 baseline for comparison
            sx1, sy1 = scale_overview_to_screen(coarse_ox, coarse_oy)
            stage1_only_predictions[case.case_id] = GuiAction(
                action=case.expected_action,
                target_label=case.target_label,
                frame_sha256=res.overview_stamp.frame_sha256,
                step_id=res.overview_stamp.step_id,
                x=sx1,
                y=sy1,
            )

        # Confirm dataset indeed exercises small <=24x24 toolbar icons and Stage 1 alone fails
        self.assertGreaterEqual(small_icon_cases, 15)
        stage1_score = score_click_parity(cases, stage1_only_predictions, min_agreement=0.98)
        self.assertFalse(stage1_score["passed"])

        # Playbook F1 achieves 50/50 (>= 98%) with 44.44% fewer visual tokens
        f1_score = score_click_parity(cases, predictions, min_agreement=0.98)
        self.assertEqual(f1_score["total"], 50)
        self.assertEqual(f1_score["matches"], 50)
        self.assertEqual(f1_score["agreement"], 1.0)
        self.assertTrue(f1_score["passed"])
        self.assertEqual(total_f1_tokens, 50 * 720)
        self.assertEqual(total_baseline_tokens, 50 * 1296)
        self.assertAlmostEqual(
            (total_baseline_tokens - total_f1_tokens) / total_baseline_tokens * 100.0,
            44.444444,
            places=5,
        )


if __name__ == "__main__":
    unittest.main()
