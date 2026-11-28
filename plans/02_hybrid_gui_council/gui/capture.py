"""Screen capture, Inkling 2 Mini ViT token budgeting, and Playbook F1 ROI helpers.

Python 3.14 stdlib only. Supports mock (deterministic synthetic PNGs),
Wayland (`grim`), and X11 (`scrot`) backends with injectable command runners.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
import shutil
import struct
import subprocess
import zlib

from common.gui_schemas import FrameStamp

VALID_CAPTURE_BACKENDS = ("mock", "grim", "scrot", "auto")
VALID_CAPTURE_MODES = ("1080p", "720p_overview", "roi_crop")


@dataclass(frozen=True)
class CapturedFrame:
    """One captured desktop frame with its immutable FrameStamp and raw image bytes."""

    stamp: FrameStamp
    image_bytes: bytes
    mime_type: str = "image/png"
    ocr_text: str = ""


def visual_tokens_for(width: int, height: int) -> int:
    """Inkling 2 Mini ViT geometry: 20x20 patches with 2x2 merge = 40 px/token.

    Examples:
        1920x1080 -> 48 * 27 = 1,296 tokens
        1280x720  -> 32 * 18 = 576 tokens
        480x480   -> 12 * 12 = 144 tokens
    """
    if width <= 0 or height <= 0:
        raise ValueError(f"width and height must be positive, got {width}x{height}")
    return ((width + 39) // 40) * ((height + 39) // 40)


def compute_roi_box(
    x: int,
    y: int,
    width: int = 1920,
    height: int = 1080,
    crop_size: int = 480,
) -> tuple[int, int, int, int]:
    """Playbook F1 helper: clamped (x1, y1, x2, y2) centered on (x, y) inside screen bounds."""
    if width <= 0 or height <= 0 or crop_size <= 0:
        raise ValueError("width, height, and crop_size must be positive")
    cw = min(crop_size, width)
    ch = min(crop_size, height)
    x1 = max(0, min(int(x) - cw // 2, width - cw))
    y1 = max(0, min(int(y) - ch // 2, height - ch))
    return (x1, y1, x1 + cw, y1 + ch)


def map_roi_to_screen(rx: int, ry: int, roi_origin: tuple[int, int]) -> tuple[int, int]:
    """Translate ROI-local coordinates (rx, ry) back into full-screen coordinates."""
    ox, oy = roi_origin
    return (int(ox) + int(rx), int(oy) + int(ry))


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _synthetic_png(
    width: int,
    height: int,
    *,
    step_id: int,
    mode: str,
    roi_origin: tuple[int, int],
    window_title: str,
) -> bytes:
    """Build a minimal valid deterministic PNG of (width, height) in pure stdlib."""
    signature = b"\x89PNG\r\n\x1a\n"
    # 1-bit grayscale (bit_depth=1, color_type=0) keeps scanline buffer tiny (~260 KB at 1080p).
    ihdr = struct.pack(">IIBBBBB", width, height, 1, 0, 0, 0, 0)
    row_bytes = (width + 7) // 8
    fill = (step_id * 37) & 0xFF
    raw_scanlines = (b"\x00" + bytes([fill]) * row_bytes) * height
    idat = zlib.compress(raw_scanlines, level=1)
    meta = f"step_id={step_id};mode={mode};origin={roi_origin[0]},{roi_origin[1]};win={window_title}".encode(
        "utf-8", errors="replace"
    )
    text_chunk = b"Comment\x00" + meta
    return (
        signature
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"tEXt", text_chunk)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def _resolve_capture_backend(backend: str) -> str:
    if backend != "auto":
        return backend
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("grim"):
        return "grim"
    if os.environ.get("DISPLAY") and shutil.which("scrot"):
        return "scrot"
    return "mock"


class ScreenCapture:
    """Desktop frame capture wrapper with monotonic step IDs and SHA-256 stamping."""

    def __init__(
        self,
        backend: str = "mock",
        width: int = 1920,
        height: int = 1080,
        runner=None,
    ) -> None:
        if backend not in VALID_CAPTURE_BACKENDS:
            raise ValueError(f"unsupported capture backend {backend!r}")
        if width <= 0 or height <= 0:
            raise ValueError(f"width and height must be positive, got {width}x{height}")
        self.backend = _resolve_capture_backend(backend)
        self.width = width
        self.height = height
        self.runner = runner
        self._step_id = 0

    @property
    def step_id(self) -> int:
        """Latest monotonic step ID issued (0 before first capture)."""
        return self._step_id

    def _validate_roi(self, roi: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        if len(roi) != 4:
            raise ValueError("roi must be a 4-tuple (x1, y1, x2, y2)")
        x1, y1, x2, y2 = (int(v) for v in roi)
        if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1 or x2 > self.width or y2 > self.height:
            raise ValueError(
                f"invalid roi {roi!r} for screen bounds {self.width}x{self.height}"
            )
        return (x1, y1, x2, y2)

    def _frame_geometry(
        self,
        mode: str,
        roi: tuple[int, int, int, int] | None,
    ) -> tuple[int, int, tuple[int, int], tuple[int, int, int, int] | None]:
        if mode not in VALID_CAPTURE_MODES:
            raise ValueError(f"unsupported capture mode {mode!r}")
        if roi is not None:
            x1, y1, x2, y2 = self._validate_roi(roi)
            return (x2 - x1, y2 - y1, (x1, y1), (x1, y1, x2, y2))
        if mode == "roi_crop":
            raise ValueError("roi_crop mode requires an explicit roi box")
        if mode == "720p_overview":
            return (min(1280, self.width), min(720, self.height), (0, 0), None)
        return (self.width, self.height, (0, 0), None)

    def build_command(
        self,
        mode: str = "1080p",
        roi: tuple[int, int, int, int] | None = None,
    ) -> list[str]:
        """Pure helper returning the exact argv list for the configured backend."""
        frame_w, frame_h, _origin, clean_roi = self._frame_geometry(mode, roi)

        if self.backend == "mock":
            cmd = ["mock-capture", "--mode", mode, "--size", f"{frame_w}x{frame_h}"]
            if clean_roi is not None:
                x1, y1, x2, y2 = clean_roi
                cmd.extend(["--roi", f"{x1},{y1},{x2},{y2}"])
            return cmd

        if self.backend == "grim":
            cmd = ["grim", "-t", "png"]
            if clean_roi is not None:
                x1, y1, x2, y2 = clean_roi
                cmd.extend(["-g", f"{x1},{y1} {x2 - x1}x{y2 - y1}"])
            elif mode == "720p_overview" and self.width > 0:
                scale = frame_w / self.width
                cmd.extend(["-s", f"{scale:.6f}"])
            cmd.append("-")
            return cmd

        if self.backend == "scrot":
            cmd = ["scrot", "--silent", "--format", "png"]
            if clean_roi is not None:
                x1, y1, x2, y2 = clean_roi
                cmd.extend(["--autoselect", f"{x1},{y1},{x2 - x1},{y2 - y1}"])
            cmd.append("-")
            return cmd

        raise ValueError(f"unsupported capture backend {self.backend!r}")

    def capture(
        self,
        mode: str = "1080p",
        roi: tuple[int, int, int, int] | None = None,
        window_title: str = "",
        ocr_text: str = "",
    ) -> CapturedFrame:
        """Capture one frame, compute its SHA-256 digest, and issue the next monotonic step_id."""
        frame_w, frame_h, roi_origin, clean_roi = self._frame_geometry(mode, roi)
        next_step = self._step_id + 1

        if self.backend == "mock":
            image_bytes = _synthetic_png(
                frame_w,
                frame_h,
                step_id=next_step,
                mode=mode,
                roi_origin=roi_origin,
                window_title=window_title,
            )
        else:
            cmd = self.build_command(mode=mode, roi=clean_roi)
            if self.runner is not None:
                out = self.runner(cmd)
                image_bytes = out.stdout if hasattr(out, "stdout") else bytes(out)
            else:
                proc = subprocess.run(cmd, capture_output=True, check=True, timeout=10)
                image_bytes = proc.stdout

        self._step_id = next_step
        digest = hashlib.sha256(image_bytes).hexdigest()
        stamp = FrameStamp(
            frame_sha256=digest,
            step_id=next_step,
            width=frame_w,
            height=frame_h,
            ts=datetime.now(timezone.utc).isoformat(),
            mode=mode,
            window_title=window_title,
            roi_origin=roi_origin,
        )
        return CapturedFrame(
            stamp=stamp,
            image_bytes=image_bytes,
            mime_type="image/png",
            ocr_text=ocr_text,
        )
