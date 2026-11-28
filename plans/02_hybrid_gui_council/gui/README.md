# gui — Desktop Capture, Action Grammar & Input Automation (Phase 2)

Python 3.14 stdlib-only computer-use harness for Inkling 2 Mini on Arch Linux.
Provides frame capture with stale-frame hashing, strict action JSON/GBNF
validation with a `<= 60` token budget, and shell-free input dispatch.

## Architecture

### Core Modules (`gui/` core)
- [`capture.py`](capture.py) — `ScreenCapture`, `CapturedFrame`,
  `visual_tokens_for`, `compute_roi_box`, and `map_roi_to_screen`.
  Stamps every captured frame with `frame_sha256` and a monotonic `step_id`
  starting at `1` (`common.gui_schemas.FrameStamp`) so stale model replies are
  rejected before any click executes.
- [`action.gbnf`](action.gbnf) — Strict GBNF grammar constraining `llama-server`
  output to a single JSON object matching `common.gui_schemas.GUI_ACTION_JSON_SCHEMA`
  (only the 9 `VALID_GUI_ACTIONS`, bounded coordinates, bounded strings, no
  markdown fences or prose).
- [`schema.py`](schema.py) — `ActionTokenBudget`, `estimate_action_tokens`,
  `parse_action_json`, `validate_action_budget`, `load_action_gbnf`, and
  `openai_response_format()` (compatible with both `llama-server` and
  `flm serve`).
- [`input.py`](input.py) — `InputDispatcher` and `DispatchResult`. Defaults to
  `backend="mock"` and `dry_run=True`, records all actions in `history`, and
  never uses `shell=True` (passes `--` before arbitrary text/key arguments).

### Policy & Orchestration Layers
- `policy.py`, `loop.py`, and `pilot.py` layer window allowlists, destructive
  action confirmation, prompt-injection defense, and pre-click drift re-capture
  on top of the core capture/schema/input primitives.

## Display Backends

| Layer | Wayland | X11 | Test / Safe Default |
|---|---|---|---|
| Screen capture | `grim` | `scrot` | `mock` (synthetic deterministic PNGs) |
| Input dispatch | `ydotool` | `xdotool` | `mock` / `dry_run=True` |

When `backend="auto"`, `ScreenCapture` and `InputDispatcher` inspect
`WAYLAND_DISPLAY` / `DISPLAY` and binary availability, falling back to `"mock"`
in headless or test environments.

## Playbook F1: Two-Stage 720p + ROI Crop Mode

Inkling 2 Mini's ViT uses `20x20` patches with a `2x2` merge (`40 px/token`):

| Mode | Resolution | ViT Tokens | Purpose |
|---|---|---:|---|
| `1080p` | `1920 x 1080` | `1,296` | Default full-screen step |
| `720p_overview` | `1280 x 720` | `576` | Coarse overview (~2.25x less ViT + prefill work) |
| `roi_crop` | `480 x 480` | `144` | Precision follow-up click around coarse target |

`compute_roi_box(x, y, width=1920, height=1080, crop_size=480)` returns a
clamped `(x1, y1, x2, y2)` crop centered on `(x, y)`, and
`map_roi_to_screen(rx, ry, roi_origin)` translates ROI-local coordinates back to
full-screen coordinates.

## Action-Token Budget (`<= 60` tokens/step)

Inkling 2 Mini exhibits `+38%` default verbosity (`plan.md` §2.1, §4 Step 2.2).
At `>= 10 tok/s` decode, capping every GUI step at `<= 60` action tokens keeps
decode latency at `<= 5–6 s` so end-to-end `p50 <= 8.0 s/step` remains
achievable. `ActionTokenBudget(max_tokens=60)` enforces both the actual
completion token count (when reported by the server) and a deterministic stdlib
token estimate, rejecting oversized or prose-wrapped responses with `SchemaError`.

## Run Core Tests

```bash
python3 -m unittest gui/tests/test_gui_core.py -v
```
