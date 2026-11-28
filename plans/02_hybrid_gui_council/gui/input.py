"""Desktop input automation wrapper for Wayland (ydotool), X11 (xdotool), and mock.

Python 3.14 stdlib only. Defaults to dry_run=True and never uses shell=True.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import shutil
import subprocess

from common.gui_schemas import GuiAction, SchemaError

VALID_INPUT_BACKENDS = ("mock", "ydotool", "xdotool", "auto")
CONTROL_ONLY_ACTIONS = frozenset({"wait", "done", "escalate_cloud"})

# Linux evdev keycodes for ydotool `key <code:state>` sequences.
_YDOTOOL_KEYCODES: dict[str, str] = {
    "esc": "1",
    "escape": "1",
    "1": "2",
    "2": "3",
    "3": "4",
    "4": "5",
    "5": "6",
    "6": "7",
    "7": "8",
    "8": "9",
    "9": "10",
    "0": "11",
    "minus": "12",
    "equal": "13",
    "backspace": "14",
    "tab": "15",
    "q": "16",
    "w": "17",
    "e": "18",
    "r": "19",
    "t": "20",
    "y": "21",
    "u": "22",
    "i": "23",
    "o": "24",
    "p": "25",
    "enter": "28",
    "return": "28",
    "ctrl": "29",
    "control": "29",
    "lctrl": "29",
    "a": "30",
    "s": "31",
    "d": "32",
    "f": "33",
    "g": "34",
    "h": "35",
    "j": "36",
    "k": "37",
    "l": "38",
    "lshift": "42",
    "shift": "42",
    "z": "44",
    "x": "45",
    "c": "46",
    "v": "47",
    "b": "48",
    "n": "49",
    "m": "50",
    "alt": "56",
    "lalt": "56",
    "space": "57",
    "f1": "59",
    "f2": "60",
    "f3": "61",
    "f4": "62",
    "f5": "63",
    "f6": "64",
    "f7": "65",
    "f8": "66",
    "f9": "67",
    "f10": "68",
    "f11": "87",
    "f12": "88",
    "up": "103",
    "pageup": "104",
    "left": "105",
    "right": "106",
    "end": "107",
    "down": "108",
    "pagedown": "109",
    "delete": "111",
    "super": "125",
    "meta": "125",
    "win": "125",
}


@dataclass(frozen=True)
class DispatchResult:
    """Outcome of building or executing one GUI input action."""

    ok: bool
    backend: str
    action: str
    command: list[str]
    dry_run: bool
    note: str = ""


def _resolve_input_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("ydotool"):
        return "ydotool"
    if os.environ.get("DISPLAY") and shutil.which("xdotool"):
        return "xdotool"
    return "mock"


def _check_no_nul(value: str, field_name: str) -> None:
    if "\x00" in value:
        raise SchemaError(f"{field_name} must not contain NUL bytes")


def _ydotool_hotkey_args(keys: list[str]) -> list[str]:
    codes: list[str] = []
    for k in keys:
        _check_no_nul(k, "keys")
        norm = k.strip().lower()
        code = _YDOTOOL_KEYCODES.get(norm)
        if code is None:
            raise ValueError(f"unsupported ydotool key name {k!r}")
        codes.append(code)
    press = [f"{c}:1" for c in codes]
    release = [f"{c}:0" for c in reversed(codes)]
    return ["ydotool", "key", *press, *release]


class InputDispatcher:
    """Executes validated GuiAction objects as shell-free argv lists."""

    def __init__(
        self,
        backend: str = "mock",
        dry_run: bool = True,
        runner=None,
    ) -> None:
        if backend not in VALID_INPUT_BACKENDS:
            raise ValueError(f"unsupported input backend {backend!r}")
        self.backend = _resolve_input_backend(backend)
        self.dry_run = bool(dry_run)
        self.runner = runner
        self.history: list[DispatchResult] = []

    def build_commands(self, action: GuiAction) -> list[list[str]]:
        """Build the ordered sequence of argv commands required for *action*."""
        action.validate()
        act = action.action

        if act == "type_text":
            assert action.text is not None
            _check_no_nul(action.text, "text")
        if act == "hotkey":
            assert action.keys is not None
            for k in action.keys:
                _check_no_nul(k, "keys")

        if self.backend == "mock":
            return [self._build_mock_command(action)]

        if act in CONTROL_ONLY_ACTIONS:
            return []

        if self.backend == "xdotool":
            return [self._build_xdotool_command(action)]

        if self.backend == "ydotool":
            return self._build_ydotool_commands(action)

        raise ValueError(f"unsupported input backend {self.backend!r}")

    def _build_mock_command(self, action: GuiAction) -> list[str]:
        act = action.action
        if act in {"click", "double_click", "right_click"}:
            return ["mock-input", act, str(action.x), str(action.y)]
        if act == "type_text":
            return ["mock-input", "type_text", action.text or ""]
        if act == "hotkey":
            return ["mock-input", "hotkey", "+".join(action.keys or [])]
        if act == "scroll":
            return [
                "mock-input",
                "scroll",
                str(action.scroll_dx or 0),
                str(action.scroll_dy or 0),
            ]
        return ["mock-input", act]

    def _build_xdotool_command(self, action: GuiAction) -> list[str]:
        act = action.action
        if act == "click":
            return ["xdotool", "mousemove", "--sync", str(action.x), str(action.y), "click", "1"]
        if act == "double_click":
            return [
                "xdotool",
                "mousemove",
                "--sync",
                str(action.x),
                str(action.y),
                "click",
                "--repeat",
                "2",
                "--delay",
                "50",
                "1",
            ]
        if act == "right_click":
            return ["xdotool", "mousemove", "--sync", str(action.x), str(action.y), "click", "3"]
        if act == "type_text":
            return ["xdotool", "type", "--clearmodifiers", "--delay", "12", "--", action.text or ""]
        if act == "hotkey":
            return ["xdotool", "key", "--clearmodifiers", "--", "+".join(action.keys or [])]
        if act == "scroll":
            dx = int(action.scroll_dx or 0)
            dy = int(action.scroll_dy or 0)
            cmd = ["xdotool"]
            if dy != 0:
                btn_y = "4" if dy > 0 else "5"
                cmd.extend(["click", "--repeat", str(abs(dy)), btn_y])
            if dx != 0:
                btn_x = "6" if dx < 0 else "7"
                cmd.extend(["click", "--repeat", str(abs(dx)), btn_x])
            if len(cmd) == 1:
                return []
            return cmd
        return []

    def _build_ydotool_commands(self, action: GuiAction) -> list[list[str]]:
        act = action.action
        if act == "click":
            return [
                ["ydotool", "mousemove", "--absolute", "-x", str(action.x), "-y", str(action.y)],
                ["ydotool", "click", "0xC0"],
            ]
        if act == "double_click":
            return [
                ["ydotool", "mousemove", "--absolute", "-x", str(action.x), "-y", str(action.y)],
                ["ydotool", "click", "--repeat", "2", "--next-delay", "50", "0xC0"],
            ]
        if act == "right_click":
            return [
                ["ydotool", "mousemove", "--absolute", "-x", str(action.x), "-y", str(action.y)],
                ["ydotool", "click", "0xC1"],
            ]
        if act == "type_text":
            return [["ydotool", "type", "--", action.text or ""]]
        if act == "hotkey":
            return [_ydotool_hotkey_args(action.keys or [])]
        if act == "scroll":
            dx = int(action.scroll_dx or 0)
            dy = int(action.scroll_dy or 0)
            return [["ydotool", "mousemove", "--wheel", "-x", str(dx), "-y", str(dy)]]
        return []

    def build_command(self, action: GuiAction) -> list[str]:
        """Build the primary argv list for *action* (never shell=True)."""
        cmds = self.build_commands(action)
        if not cmds:
            return []
        return cmds[0]

    def execute(self, action: GuiAction) -> DispatchResult:
        """Validate *action*, record history, and run argv commands only when live."""
        action.validate()
        cmds = self.build_commands(action)
        primary_cmd = cmds[0] if cmds else []

        if action.action in CONTROL_ONLY_ACTIONS:
            res = DispatchResult(
                ok=True,
                backend=self.backend,
                action=action.action,
                command=primary_cmd,
                dry_run=self.dry_run,
                note=f"control action {action.action}: no OS input dispatched",
            )
            self.history.append(res)
            return res

        if self.dry_run or self.backend == "mock":
            mode_note = "mock execution" if self.backend == "mock" else "dry_run=True"
            res = DispatchResult(
                ok=True,
                backend=self.backend,
                action=action.action,
                command=primary_cmd,
                dry_run=self.dry_run,
                note=mode_note,
            )
            self.history.append(res)
            return res

        for cmd in cmds:
            if not cmd:
                continue
            if self.runner is not None:
                self.runner(cmd)
            else:
                subprocess.run(cmd, shell=False, capture_output=True, check=True, timeout=10)

        note = f"dispatched {len(cmds)} command(s)" if len(cmds) > 1 else "dispatched"
        res = DispatchResult(
            ok=True,
            backend=self.backend,
            action=action.action,
            command=primary_cmd,
            dry_run=False,
            note=note,
        )
        self.history.append(res)
        return res
