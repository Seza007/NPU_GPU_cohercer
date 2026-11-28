"""Unit tests for gui/ core modules (capture, action.gbnf, schema, input).

All tests run strictly offline in mock / dry-run mode with injectable runners.
"""
from __future__ import annotations

import hashlib
import json
import re
import unittest

from common.gui_schemas import GUI_ACTION_JSON_SCHEMA, VALID_GUI_ACTIONS, GuiAction, SchemaError
import gui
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

SHA_SAMPLE = "0123456789abcdef0123456789abcdef"


class PackageExportTests(unittest.TestCase):
    def test_core_exports_without_importing_policy_or_loop(self) -> None:
        import subprocess
        import sys

        for name in (
            "CapturedFrame",
            "ScreenCapture",
            "compute_roi_box",
            "map_roi_to_screen",
            "visual_tokens_for",
            "ACTION_GBNF_PATH",
            "ActionTokenBudget",
            "parse_action_json",
            "validate_action_budget",
            "DispatchResult",
            "InputDispatcher",
        ):
            self.assertTrue(hasattr(gui, name), f"missing export {name}")
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import gui, sys; "
                    "assert 'gui.policy' not in sys.modules, 'gui.policy imported'; "
                    "assert 'gui.loop' not in sys.modules, 'gui.loop imported'"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)


class CaptureAndRoiTests(unittest.TestCase):
    def test_visual_tokens_geometry(self) -> None:
        self.assertEqual(visual_tokens_for(1920, 1080), 1296)
        self.assertEqual(visual_tokens_for(1280, 720), 576)
        self.assertEqual(visual_tokens_for(480, 480), 144)
        self.assertEqual(visual_tokens_for(41, 41), 4)
        with self.assertRaises(ValueError):
            visual_tokens_for(0, 1080)
        with self.assertRaises(ValueError):
            visual_tokens_for(1920, -1)

    def test_compute_roi_box_centering_and_clamping(self) -> None:
        # Center of 1080p screen
        self.assertEqual(compute_roi_box(960, 540), (720, 300, 1200, 780))
        # Top-left clamping preserves 480x480 size
        self.assertEqual(compute_roi_box(10, 10), (0, 0, 480, 480))
        # Bottom-right clamping preserves 480x480 size
        self.assertEqual(compute_roi_box(1915, 1075), (1440, 600, 1920, 1080))
        # Out-of-bounds center clamps cleanly
        self.assertEqual(compute_roi_box(-100, 5000), (0, 600, 480, 1080))
        # Screen smaller than crop_size
        self.assertEqual(compute_roi_box(100, 100, width=320, height=240, crop_size=480), (0, 0, 320, 240))

    def test_map_roi_to_screen(self) -> None:
        box = compute_roi_box(1900, 1060)
        origin = (box[0], box[1])
        self.assertEqual(origin, (1440, 600))
        self.assertEqual(map_roi_to_screen(240, 240, origin), (1680, 840))
        self.assertEqual(map_roi_to_screen(0, 0, origin), (1440, 600))

    def test_mock_capture_monotonic_step_and_sha256(self) -> None:
        cap = ScreenCapture(backend="mock", width=1920, height=1080)
        self.assertEqual(cap.step_id, 0)

        f1 = cap.capture(mode="1080p", window_title="Editor", ocr_text="Save")
        self.assertIsInstance(f1, CapturedFrame)
        self.assertTrue(f1.image_bytes.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertEqual(f1.mime_type, "image/png")
        self.assertEqual(f1.ocr_text, "Save")
        self.assertEqual(f1.stamp.step_id, 1)
        self.assertEqual(f1.stamp.width, 1920)
        self.assertEqual(f1.stamp.height, 1080)
        self.assertEqual(f1.stamp.visual_token_estimate(), 1296)
        self.assertEqual(f1.stamp.frame_sha256, hashlib.sha256(f1.image_bytes).hexdigest())

        f2 = cap.capture(mode="720p_overview")
        self.assertEqual(f2.stamp.step_id, 2)
        self.assertEqual(f2.stamp.width, 1280)
        self.assertEqual(f2.stamp.height, 720)
        self.assertEqual(f2.stamp.visual_token_estimate(), 576)
        self.assertNotEqual(f1.stamp.frame_sha256, f2.stamp.frame_sha256)

        roi = compute_roi_box(100, 200)
        f3 = cap.capture(mode="roi_crop", roi=roi)
        self.assertEqual(f3.stamp.step_id, 3)
        self.assertEqual(f3.stamp.width, 480)
        self.assertEqual(f3.stamp.height, 480)
        self.assertEqual(f3.stamp.roi_origin, (0, 0))
        self.assertEqual(f3.stamp.visual_token_estimate(), 144)

    def test_grim_and_scrot_command_generation_and_injectable_runner(self) -> None:
        grim_cap = ScreenCapture(backend="grim", width=1920, height=1080)
        self.assertEqual(grim_cap.build_command(mode="1080p"), ["grim", "-t", "png", "-"])
        self.assertEqual(
            grim_cap.build_command(mode="roi_crop", roi=(100, 200, 580, 680)),
            ["grim", "-t", "png", "-g", "100,200 480x480", "-"],
        )
        overview_cmd = grim_cap.build_command(mode="720p_overview")
        self.assertEqual(overview_cmd[:4], ["grim", "-t", "png", "-s"])
        self.assertEqual(overview_cmd[-1], "-")

        scrot_cap = ScreenCapture(backend="scrot", width=1920, height=1080)
        self.assertEqual(
            scrot_cap.build_command(mode="1080p"),
            ["scrot", "--silent", "--format", "png", "-"],
        )
        self.assertEqual(
            scrot_cap.build_command(mode="roi_crop", roi=(10, 20, 490, 500)),
            ["scrot", "--silent", "--format", "png", "--autoselect", "10,20,480,480", "-"],
        )

        recorded_cmds: list[list[str]] = []

        def fake_runner(cmd: list[str]) -> bytes:
            recorded_cmds.append(cmd)
            return b"\x89PNG\r\n\x1a\nFAKE_GRIM_FRAME"

        runner_cap = ScreenCapture(backend="grim", runner=fake_runner)
        frame = runner_cap.capture(mode="roi_crop", roi=(0, 0, 480, 480))
        self.assertEqual(recorded_cmds, [["grim", "-t", "png", "-g", "0,0 480x480", "-"]])
        self.assertEqual(frame.stamp.step_id, 1)
        self.assertEqual(frame.stamp.frame_sha256, hashlib.sha256(b"\x89PNG\r\n\x1a\nFAKE_GRIM_FRAME").hexdigest())

    def test_capture_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            ScreenCapture(backend="unknown")
        cap = ScreenCapture(backend="mock")
        with self.assertRaises(ValueError):
            cap.capture(mode="roi_crop", roi=None)
        with self.assertRaises(ValueError):
            cap.build_command(mode="1080p", roi=(0, 0, 2000, 480))
        with self.assertRaises(ValueError):
            cap.build_command(mode="bad_mode")


class GrammarAndSchemaTests(unittest.TestCase):
    def test_action_gbnf_exists_and_matches_schema_constants(self) -> None:
        self.assertTrue(ACTION_GBNF_PATH.is_file())
        gbnf = load_action_gbnf()
        self.assertIn("root ::= gui-action", gbnf)

        enum_match = re.search(r"^action-enum ::= (.+)$", gbnf, flags=re.MULTILINE)
        self.assertIsNotNone(enum_match)
        parsed_actions = tuple(re.findall(r'"\\"([^"\\]+)\\""', enum_match.group(1)))
        self.assertEqual(parsed_actions, VALID_GUI_ACTIONS)

        for required_key in GUI_ACTION_JSON_SCHEMA["required"]:
            self.assertIn(f'\\"{required_key}\\"', gbnf)
        self.assertIn("{0,240}", gbnf)
        self.assertIn("{0,120}", gbnf)
        self.assertIn("{16,64}", gbnf)
        self.assertIn("{0,3}", gbnf)
        self.assertIn("7680", gbnf)
        self.assertIn("4320", gbnf)

    def test_openai_response_format(self) -> None:
        fmt = openai_response_format()
        self.assertEqual(fmt["type"], "json_schema")
        self.assertTrue(fmt["json_schema"]["strict"])
        self.assertEqual(fmt["json_schema"]["schema"], GUI_ACTION_JSON_SCHEMA)

    def test_parse_action_json_accepts_valid_and_strips_whitespace(self) -> None:
        payload = json.dumps(
            {
                "action": "click",
                "x": 640,
                "y": 360,
                "target_label": "Save button",
                "frame_sha256": SHA_SAMPLE,
                "step_id": 1,
            }
        )
        action = parse_action_json(f"  \n{payload}\n  ")
        self.assertEqual(action.action, "click")
        self.assertEqual((action.x, action.y), (640, 360))

    def test_parse_action_json_rejects_prose_fences_extra_fields_and_bad_values(self) -> None:
        valid = {
            "action": "click",
            "x": 100,
            "y": 200,
            "target_label": "OK",
            "frame_sha256": SHA_SAMPLE,
            "step_id": 1,
        }
        raw_valid = json.dumps(valid)

        bad_inputs = [
            "",
            "   ",
            f"Sure! Here is the JSON:\n{raw_valid}",
            f"{raw_valid}\nDone.",
            f"```json\n{raw_valid}\n```",
            "[1, 2, 3]",
            json.dumps({**valid, "extra_field": "nope"}),
            json.dumps({**valid, "action": "shell_exec"}),
            json.dumps({**valid, "x": -1}),
            json.dumps({**valid, "x": 9000}),
            json.dumps({**valid, "y": True}),
            json.dumps({**valid, "step_id": 0}),
            json.dumps({**valid, "frame_sha256": "short"}),
            json.dumps({**valid, "scroll_dy": 99}),
        ]
        for bad in bad_inputs:
            with self.assertRaises(SchemaError, msg=f"expected SchemaError for {bad!r}"):
                parse_action_json(bad)

    def test_token_budget_enforcement(self) -> None:
        compact = json.dumps(
            {
                "action": "click",
                "x": 320,
                "y": 240,
                "target_label": "Submit",
                "frame_sha256": SHA_SAMPLE,
                "step_id": 2,
            },
            separators=(",", ":"),
        )
        self.assertLessEqual(estimate_action_tokens(compact), 60)
        act = validate_action_budget(compact, max_tokens=60)
        self.assertEqual(act.action, "click")

        # Actual token count override > 60 fails even for compact JSON
        with self.assertRaises(SchemaError):
            validate_action_budget(compact, max_tokens=60, actual_tokens=61)

        # Verbose >60-token payload fails even when actual_tokens is None
        oversized = json.dumps(
            {
                "action": "type_text",
                "text": " ".join(["word"] * 45),
                "target_label": "Search box with a very descriptive verbose label",
                "frame_sha256": SHA_SAMPLE,
                "step_id": 3,
                "reasoning_brief": " ".join(["reason"] * 18),
            }
        )
        self.assertGreater(estimate_action_tokens(oversized), 60)
        with self.assertRaises(SchemaError):
            validate_action_budget(oversized, max_tokens=60)

        with self.assertRaises(SchemaError):
            ActionTokenBudget(max_tokens=0).check(compact)


class InputDispatcherTests(unittest.TestCase):
    def _sample_actions(self) -> list[GuiAction]:
        return [
            GuiAction(action="click", x=100, y=200, target_label="btn", frame_sha256=SHA_SAMPLE, step_id=1),
            GuiAction(action="double_click", x=120, y=220, target_label="icon", frame_sha256=SHA_SAMPLE, step_id=2),
            GuiAction(action="right_click", x=140, y=240, target_label="menu", frame_sha256=SHA_SAMPLE, step_id=3),
            GuiAction(action="type_text", text="hello; rm -rf /", target_label="input", frame_sha256=SHA_SAMPLE, step_id=4),
            GuiAction(action="hotkey", keys=["ctrl", "c"], target_label="copy", frame_sha256=SHA_SAMPLE, step_id=5),
            GuiAction(action="scroll", scroll_dx=0, scroll_dy=-3, target_label="page", frame_sha256=SHA_SAMPLE, step_id=6),
            GuiAction(action="wait", target_label="spinner", frame_sha256=SHA_SAMPLE, step_id=7),
            GuiAction(action="done", target_label="complete", frame_sha256=SHA_SAMPLE, step_id=8),
            GuiAction(action="escalate_cloud", target_label="error dialog", frame_sha256=SHA_SAMPLE, step_id=9),
        ]

    def test_command_generation_for_all_9_actions_all_backends(self) -> None:
        actions = self._sample_actions()
        self.assertEqual([a.action for a in actions], [
            "click", "double_click", "right_click", "type_text", "hotkey",
            "scroll", "wait", "done", "escalate_cloud",
        ])

        mock_disp = InputDispatcher(backend="mock", dry_run=True)
        for act in actions:
            cmd = mock_disp.build_command(act)
            self.assertIsInstance(cmd, list)
            self.assertEqual(cmd[0], "mock-input")
            self.assertEqual(cmd[1], act.action)

        xd_disp = InputDispatcher(backend="xdotool", dry_run=True)
        for act in actions:
            cmd = xd_disp.build_command(act)
            self.assertIsInstance(cmd, list)
            if act.action in {"wait", "done", "escalate_cloud"}:
                self.assertEqual(cmd, [])
            else:
                self.assertEqual(cmd[0], "xdotool")
        self.assertIn("--", xd_disp.build_command(actions[3]))
        self.assertEqual(xd_disp.build_command(actions[3])[-1], "hello; rm -rf /")

        yd_disp = InputDispatcher(backend="ydotool", dry_run=True)
        for act in actions:
            cmds = yd_disp.build_commands(act)
            cmd = yd_disp.build_command(act)
            self.assertIsInstance(cmd, list)
            if act.action in {"wait", "done", "escalate_cloud"}:
                self.assertEqual(cmds, [])
                self.assertEqual(cmd, [])
            else:
                self.assertEqual(cmd[0], "ydotool")
        # ydotool click produces [mousemove, click]
        self.assertEqual(len(yd_disp.build_commands(actions[0])), 2)
        self.assertEqual(yd_disp.build_commands(actions[0])[1], ["ydotool", "click", "0xC0"])
        # ydotool hotkey maps ctrl+c to evdev press/release
        self.assertEqual(
            yd_disp.build_command(actions[4]),
            ["ydotool", "key", "29:1", "46:1", "46:0", "29:0"],
        )
        # ydotool type_text isolates arbitrary text behind --
        self.assertEqual(
            yd_disp.build_command(actions[3]),
            ["ydotool", "type", "--", "hello; rm -rf /"],
        )

    def test_dry_run_and_mock_never_invoke_runner(self) -> None:
        calls: list[list[str]] = []

        def spy_runner(cmd: list[str]) -> None:
            calls.append(cmd)

        for backend in ("mock", "ydotool", "xdotool"):
            disp = InputDispatcher(backend=backend, dry_run=True, runner=spy_runner)
            for act in self._sample_actions():
                res = disp.execute(act)
                self.assertTrue(res.ok)
                self.assertTrue(res.dry_run)
            self.assertEqual(len(disp.history), 9)
        self.assertEqual(calls, [])

        # mock backend never calls runner even if dry_run=False
        mock_live = InputDispatcher(backend="mock", dry_run=False, runner=spy_runner)
        for act in self._sample_actions():
            mock_live.execute(act)
        self.assertEqual(calls, [])

    def test_live_dispatch_with_injectable_runner_passes_argv_only(self) -> None:
        calls: list[list[str]] = []

        def spy_runner(cmd: list[str]) -> None:
            self.assertIsInstance(cmd, list)
            calls.append(cmd)

        disp = InputDispatcher(backend="ydotool", dry_run=False, runner=spy_runner)
        click_act = GuiAction(
            action="click", x=500, y=300, target_label="Run", frame_sha256=SHA_SAMPLE, step_id=1
        )
        res = disp.execute(click_act)
        self.assertTrue(res.ok)
        self.assertFalse(res.dry_run)
        self.assertEqual(
            calls,
            [
                ["ydotool", "mousemove", "--absolute", "-x", "500", "-y", "300"],
                ["ydotool", "click", "0xC0"],
            ],
        )

    def test_nul_bytes_in_text_or_keys_rejected(self) -> None:
        disp = InputDispatcher(backend="xdotool", dry_run=True)
        bad_text = GuiAction(
            action="type_text",
            text="abc\x00def",
            target_label="field",
            frame_sha256=SHA_SAMPLE,
            step_id=1,
        )
        with self.assertRaises(SchemaError):
            disp.build_command(bad_text)


if __name__ == "__main__":
    unittest.main()
