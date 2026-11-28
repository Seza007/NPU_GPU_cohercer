"""Deterministic 50-case synthetic 1080p desktop UI dataset for Gate G3 parity.

Python 3.14 stdlib only. Zero real user data, zero network calls, zero model I/O.
Covers 5 desktop UI categories (10 cases each = 50 total), explicitly including
small ~24x24 toolbar icons to test quantization grounding sensitivity.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import hashlib
import struct
import zlib

from common.gui_schemas import BoundingBox, VALID_GUI_ACTIONS

DATASET_WIDTH = 1920
DATASET_HEIGHT = 1080

CATEGORIES = (
    "browser_navigation",
    "modal_dialogs",
    "web_app_forms",
    "text_editors",
    "file_manager_toolbar",
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


@functools.lru_cache(maxsize=8)
def _blank_idat_chunk(width: int, height: int) -> bytes:
    # 8-bit grayscale (color_type=0): 1 filter byte (0x00) + width pixels per row.
    scanline = b"\x00" * (width + 1)
    compressed = zlib.compress(scanline * height, level=1)
    return _png_chunk(b"IDAT", compressed)


def synthesize_placeholder_png(
    case_id: str,
    width: int = DATASET_WIDTH,
    height: int = DATASET_HEIGHT,
) -> bytes:
    """Return deterministic, valid PNG bytes for a synthetic desktop screenshot."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id must be a non-empty string")
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid PNG dimensions {width}x{height}")

    signature = b"\x89PNG\r\n\x1a\n"
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    ihdr = _png_chunk(b"IHDR", ihdr_data)
    text_data = b"CaseID\x00" + case_id.encode("utf-8")
    text_chunk = _png_chunk(b"tEXt", text_data)
    idat = _blank_idat_chunk(width, height)
    iend = _png_chunk(b"IEND", b"")
    return signature + ihdr + text_chunk + idat + iend


@dataclass(frozen=True)
class ParityScreenshotCase:
    """One deterministic synthetic 1080p desktop UI grounding test case."""

    case_id: str
    category: str
    width: int
    height: int
    window_title: str
    prompt: str
    target_label: str
    target_box: BoundingBox
    expected_action: str
    synthetic_png_sha256: str

    def center_point(self) -> tuple[int, int]:
        return (
            (self.target_box.x1 + self.target_box.x2) // 2,
            (self.target_box.y1 + self.target_box.y2) // 2,
        )

    def to_dict(self) -> dict:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "width": self.width,
            "height": self.height,
            "window_title": self.window_title,
            "prompt": self.prompt,
            "target_label": self.target_label,
            "target_box": {
                "x1": self.target_box.x1,
                "y1": self.target_box.y1,
                "x2": self.target_box.x2,
                "y2": self.target_box.y2,
            },
            "expected_action": self.expected_action,
            "synthetic_png_sha256": self.synthetic_png_sha256,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ParityScreenshotCase":
        box_raw = d["target_box"]
        if isinstance(box_raw, BoundingBox):
            box = box_raw
        elif isinstance(box_raw, dict):
            box = BoundingBox(
                int(box_raw["x1"]),
                int(box_raw["y1"]),
                int(box_raw["x2"]),
                int(box_raw["y2"]),
            )
        else:
            box = BoundingBox(
                int(box_raw[0]),
                int(box_raw[1]),
                int(box_raw[2]),
                int(box_raw[3]),
            )
        return cls(
            case_id=str(d["case_id"]),
            category=str(d["category"]),
            width=int(d["width"]),
            height=int(d["height"]),
            window_title=str(d["window_title"]),
            prompt=str(d["prompt"]),
            target_label=str(d["target_label"]),
            target_box=box,
            expected_action=str(d["expected_action"]),
            synthetic_png_sha256=str(d["synthetic_png_sha256"]),
        )


# (case_id, category, window_title, prompt, target_label, (x1, y1, x2, y2), expected_action)
_CANONICAL_SPECS: tuple[tuple[str, str, str, str, str, tuple[int, int, int, int], str], ...] = (
    # --- 1. Browser tabs / navigation (10) ---
    ("brow_01", "browser_navigation", "Aurora Browser - Local Docs", "Switch to the second browser tab titled Reference Guide", "tab_reference_guide", (220, 12, 390, 44), "click"),
    ("brow_02", "browser_navigation", "Aurora Browser - Local Docs", "Close the third browser tab using its small close icon", "tab_3_close_icon", (556, 16, 580, 40), "click"),
    ("brow_03", "browser_navigation", "Aurora Browser - Sandbox Wiki", "Click the browser reload icon in the navigation bar", "nav_reload_icon", (78, 56, 102, 80), "click"),
    ("brow_04", "browser_navigation", "Aurora Browser - Sandbox Wiki", "Click the Back navigation button", "nav_back_icon", (16, 56, 40, 80), "click"),
    ("brow_05", "browser_navigation", "Aurora Browser - Release Notes", "Focus the address bar to enter a local URL", "address_bar_input", (160, 52, 1320, 84), "click"),
    ("brow_06", "browser_navigation", "Aurora Browser - Release Notes", "Toggle the bookmark star icon on the right side of the address bar", "bookmark_star_icon", (1288, 56, 1312, 80), "click"),
    ("brow_07", "browser_navigation", "Aurora Browser - Dashboard", "Open a new blank tab with the plus icon", "new_tab_plus_icon", (594, 16, 618, 40), "click"),
    ("brow_08", "browser_navigation", "Aurora Browser - Dashboard", "Open the downloads popover icon in the top toolbar", "toolbar_downloads_icon", (1740, 56, 1764, 80), "click"),
    ("brow_09", "browser_navigation", "Aurora Browser - Localhost Inspector", "Right-click the pinned Status tab to inspect tab options", "pinned_status_tab", (24, 12, 110, 44), "right_click"),
    ("brow_10", "browser_navigation", "Aurora Browser - Localhost Inspector", "Toggle reader view mode using the small page icon", "reader_mode_icon", (1252, 56, 1276, 80), "click"),

    # --- 2. Modal dialogs (10) ---
    ("modl_01", "modal_dialogs", "Preferences - Workspace Theme", "Click the Apply button in the theme modal dialog", "modal_apply_btn", (1070, 680, 1156, 714), "click"),
    ("modl_02", "modal_dialogs", "Confirm Snapshot Export", "Click Cancel to dismiss the snapshot export dialog", "modal_cancel_btn", (950, 640, 1040, 676), "click"),
    ("modl_03", "modal_dialogs", "Keyboard Shortcuts Reference", "Click the top-right close button on the shortcuts modal", "modal_close_x_icon", (1340, 224, 1364, 248), "click"),
    ("modl_04", "modal_dialogs", "Filter Rules Reset", "Click Keep Current Rules inside the confirmation modal", "modal_keep_rules_btn", (830, 610, 980, 646), "click"),
    ("modl_05", "modal_dialogs", "Print Layout Preview", "Select Landscape orientation in the print layout dialog", "radio_landscape", (710, 420, 845, 448), "click"),
    ("modl_06", "modal_dialogs", "Workspace Backup Notice", "Check the Include Synthetic Fixtures checkbox", "chk_include_fixtures", (700, 470, 920, 496), "click"),
    ("modl_07", "modal_dialogs", "Diagnostic Bundle Preview", "Click Inspect Manifest inside the diagnostic modal", "btn_inspect_manifest", (720, 630, 875, 666), "click"),
    ("modl_08", "modal_dialogs", "Archive Options", "Click Next to advance the archive wizard dialog", "wizard_next_btn", (1100, 710, 1190, 744), "click"),
    ("modl_09", "modal_dialogs", "Font Size Calibration", "Click Reset to Defaults in the font dialog", "btn_reset_defaults", (660, 660, 810, 696), "click"),
    ("modl_10", "modal_dialogs", "Session Idle Warning", "Click Continue Working in the idle reminder modal", "btn_continue_working", (990, 590, 1150, 626), "click"),

    # --- 3. Web / app forms (10) ---
    ("form_01", "web_app_forms", "Issue Tracker - New Draft", "Focus the Title text input in the issue draft form", "input_issue_title", (420, 210, 1180, 248), "click"),
    ("form_02", "web_app_forms", "Issue Tracker - New Draft", "Open the Priority dropdown selector", "select_priority_dropdown", (420, 290, 680, 326), "click"),
    ("form_03", "web_app_forms", "Issue Tracker - New Draft", "Remove the 'triage' chip by clicking its small remove icon", "tag_triage_remove_icon", (526, 368, 548, 390), "click"),
    ("form_04", "web_app_forms", "Inventory Search - Local Catalog", "Click inside the table filter query box", "input_table_filter", (310, 145, 760, 181), "click"),
    ("form_05", "web_app_forms", "Inventory Search - Local Catalog", "Click the Save Draft button at the bottom of the form", "btn_save_draft", (1020, 820, 1140, 858), "click"),
    ("form_06", "web_app_forms", "Schedule Planner", "Open the Start Date calendar picker icon", "date_picker_icon", (664, 342, 688, 366), "click"),
    ("form_07", "web_app_forms", "Schedule Planner", "Toggle the Enable Dry-Run Mode switch", "toggle_dry_run", (420, 430, 472, 456), "click"),
    ("form_08", "web_app_forms", "Metrics Query Builder", "Click the Add Filter Clause button", "btn_add_filter_clause", (360, 520, 515, 554), "click"),
    ("form_09", "web_app_forms", "Metrics Query Builder", "Click the next page arrow in the pagination bar", "pagination_next_icon", (1160, 910, 1184, 934), "click"),
    ("form_10", "web_app_forms", "Label Editor Form", "Select the 'synthetic-only' scope checkbox", "chk_synthetic_only", (420, 590, 595, 616), "click"),

    # --- 4. Text editors (10) ---
    ("edit_01", "text_editors", "HelixPad - notes_draft.md", "Switch to the utils.py editor tab", "editor_tab_utils", (390, 42, 540, 74), "click"),
    ("edit_02", "text_editors", "HelixPad - notes_draft.md", "Click the fold chevron next to line 42 in the editor gutter", "gutter_fold_line_42", (264, 412, 286, 434), "click"),
    ("edit_03", "text_editors", "HelixPad - notes_draft.md", "Toggle Case Sensitive (Aa) in the find widget", "find_match_case_icon", (1472, 102, 1496, 126), "click"),
    ("edit_04", "text_editors", "HelixPad - notes_draft.md", "Toggle Regular Expression (.*) in the find widget", "find_regex_icon", (1504, 102, 1528, 126), "click"),
    ("edit_05", "text_editors", "HelixPad - main_stub.py", "Click the Split Editor Right icon in the tab bar", "split_editor_right_icon", (1810, 46, 1834, 70), "click"),
    ("edit_06", "text_editors", "HelixPad - main_stub.py", "Toggle Soft Word Wrap from the editor toolbar", "toggle_word_wrap_icon", (1776, 46, 1800, 70), "click"),
    ("edit_07", "text_editors", "HelixPad - main_stub.py", "Click the Symbol Outline item 'compute_checksum'", "outline_compute_checksum", (36, 340, 220, 366), "click"),
    ("edit_08", "text_editors", "HelixPad - test_stub.py", "Click the Run Unit Case gutter icon next to test_basic", "gutter_run_test_icon", (262, 240, 286, 264), "click"),
    ("edit_09", "text_editors", "HelixPad - test_stub.py", "Click the Line/Column indicator in the bottom status bar", "statusbar_line_col", (1620, 1052, 1740, 1076), "click"),
    ("edit_10", "text_editors", "HelixPad - README_stub.md", "Click the Markdown Preview toggle icon", "markdown_preview_icon", (1742, 46, 1766, 70), "click"),

    # --- 5. File managers & small toolbar icons (10; explicit ~24x24 targets) ---
    ("file_01", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Up Directory toolbar icon", "toolbar_up_dir_24", (252, 54, 276, 78), "click"),
    ("file_02", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 New Folder toolbar icon", "toolbar_new_folder_24", (286, 54, 310, 78), "click"),
    ("file_03", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Grid View toggle icon", "toolbar_grid_view_24", (1720, 54, 1744, 78), "click"),
    ("file_04", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 List View toggle icon", "toolbar_list_view_24", (1750, 54, 1774, 78), "click"),
    ("file_05", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Sort Ascending icon", "toolbar_sort_asc_24", (1780, 54, 1804, 78), "click"),
    ("file_06", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Show Hidden Files icon", "toolbar_hidden_files_24", (1810, 54, 1834, 78), "click"),
    ("file_07", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Refresh Path icon", "toolbar_refresh_path_24", (1412, 54, 1436, 78), "click"),
    ("file_08", "file_manager_toolbar", "Filer - /home/demo/workspace", "Click the 24x24 Copy Path icon", "toolbar_copy_path_24", (1442, 54, 1466, 78), "click"),
    ("file_09", "file_manager_toolbar", "Filer - /home/demo/workspace", "Double-click the 'fixtures' folder row to open it", "file_row_fixtures", (300, 210, 560, 238), "double_click"),
    ("file_10", "file_manager_toolbar", "Filer - /home/demo/workspace", "Right-click 'sample_report.json' to open its context menu", "file_row_sample_report", (300, 250, 580, 278), "right_click"),
)


def _build_case(
    case_id: str,
    category: str,
    window_title: str,
    prompt: str,
    target_label: str,
    coords: tuple[int, int, int, int],
    expected_action: str,
) -> ParityScreenshotCase:
    if category not in CATEGORIES:
        raise ValueError(f"unknown category {category!r}")
    if expected_action not in VALID_GUI_ACTIONS:
        raise ValueError(f"invalid expected_action {expected_action!r}")
    x1, y1, x2, y2 = coords
    if not (0 <= x1 < x2 <= DATASET_WIDTH and 0 <= y1 < y2 <= DATASET_HEIGHT):
        raise ValueError(f"box {coords} out of 1080p bounds")
    png_bytes = synthesize_placeholder_png(case_id, DATASET_WIDTH, DATASET_HEIGHT)
    sha = hashlib.sha256(png_bytes).hexdigest()
    return ParityScreenshotCase(
        case_id=case_id,
        category=category,
        width=DATASET_WIDTH,
        height=DATASET_HEIGHT,
        window_title=window_title,
        prompt=prompt,
        target_label=target_label,
        target_box=BoundingBox(x1, y1, x2, y2),
        expected_action=expected_action,
        synthetic_png_sha256=sha,
    )


def build_synthetic_dataset(count: int = 50) -> list[ParityScreenshotCase]:
    """Build deterministic 1080p synthetic screenshot cases across 5 categories.

    When count == 50 (default), returns exactly 10 cases in each of the 5 categories.
    """
    if count < 0:
        raise ValueError("count must be non-negative")
    canonical = [_build_case(*spec) for spec in _CANONICAL_SPECS]
    if count <= len(canonical):
        return canonical[:count]

    cases = list(canonical)
    idx = len(cases)
    while len(cases) < count:
        base_spec = _CANONICAL_SPECS[idx % len(_CANONICAL_SPECS)]
        _, category, window_title, prompt, target_label, coords, expected_action = base_spec
        extra_id = f"{category[:4]}_{idx + 1:03d}"
        cases.append(
            _build_case(
                extra_id,
                category,
                window_title,
                prompt,
                target_label,
                coords,
                expected_action,
            )
        )
        idx += 1
    return cases
