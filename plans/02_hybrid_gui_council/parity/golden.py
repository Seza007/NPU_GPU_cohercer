"""Sequential offline golden-target generator & loader for UD-Q8_K_XL (Gate G3).

Runs offline CPU-mmap reference inference (`-ot exps=CPU`, no `--mlock`, never
loaded concurrently with candidate models) via an injectable `predictor(case)`
callable. Supports safe Rule-S post-generation cleanup of temporary model files.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any, Callable

from common.gui_schemas import GuiAction
from parity.dataset import ParityScreenshotCase

GOLDEN_MODEL_QUANT = "UD-Q8_K_XL"
GOLDEN_EXECUTION_POLICY = {
    "offline_only": True,
    "cpu_moe_offload": "-ot exps=CPU",
    "use_mlock": False,
    "concurrent_with_candidate": False,
}


def _validate_safe_delete_target(
    target: Path,
    safe_roots: tuple[Path, ...] | None = None,
) -> Path:
    """Ensure `target` is a regular file strictly inside an allowed temporary dir."""
    raw = Path(target)
    if raw.is_symlink():
        raise ValueError(f"Refusing to delete symlink model path: {raw}")
    resolved = raw.resolve()
    roots = tuple(
        Path(r).resolve()
        for r in (safe_roots if safe_roots is not None else (Path(tempfile.gettempdir()),))
    )
    for root in roots:
        if resolved != root and resolved.is_relative_to(root):
            break
    else:
        raise ValueError(
            f"Refusing to delete {resolved}: outside safe temporary directory {[str(r) for r in roots]}"
        )
    if not resolved.exists():
        raise FileNotFoundError(f"Temporary model path does not exist: {resolved}")
    if not resolved.is_file():
        raise ValueError(f"Refusing to delete non-file path: {resolved}")
    return resolved


def _coerce_prediction(
    case: ParityScreenshotCase,
    raw: Any,
) -> tuple[GuiAction, list[float] | None]:
    embedding: list[float] | None = None
    if isinstance(raw, GuiAction):
        action = raw.validate()
    elif isinstance(raw, (tuple, list)) and len(raw) == 2:
        act_part, vec_part = raw
        action = (
            act_part.validate()
            if isinstance(act_part, GuiAction)
            else GuiAction.from_dict(act_part)
        )
        if vec_part is not None:
            embedding = [float(x) for x in vec_part]
    elif isinstance(raw, dict):
        if "prediction" in raw and isinstance(raw["prediction"], (GuiAction, dict)):
            act_part = raw["prediction"]
            action = (
                act_part.validate()
                if isinstance(act_part, GuiAction)
                else GuiAction.from_dict(act_part)
            )
            vec_part = raw.get("embedding")
            if vec_part is not None:
                embedding = [float(x) for x in vec_part]
        elif "action" in raw and isinstance(raw["action"], (GuiAction, dict)):
            act_part = raw["action"]
            action = (
                act_part.validate()
                if isinstance(act_part, GuiAction)
                else GuiAction.from_dict(act_part)
            )
            vec_part = raw.get("embedding")
            if vec_part is not None:
                embedding = [float(x) for x in vec_part]
        else:
            action = GuiAction.from_dict(raw)
    else:
        raise TypeError(
            f"Unsupported predictor output type {type(raw).__name__} for case {case.case_id}"
        )
    return action, embedding


def generate_golden_targets(
    cases: list[ParityScreenshotCase],
    predictor: Callable[[ParityScreenshotCase], Any],
    out_path: Path,
    *,
    delete_model_after: Path | None = None,
    model_quant: str = GOLDEN_MODEL_QUANT,
    embedding_baseline_rel_l2: float | None = None,
    safe_delete_roots: tuple[Path, ...] | None = None,
) -> dict:
    """Run offline golden `predictor(case)` sequentially and write manifest JSON.

    If `delete_model_after` is provided, verifies it resides strictly inside a
    safe temporary directory and deletes it only after the manifest is persisted.
    """
    if not callable(predictor):
        raise TypeError("predictor must be callable")
    out_file = Path(out_path)

    safe_delete_target: Path | None = None
    if delete_model_after is not None:
        safe_delete_target = _validate_safe_delete_target(
            Path(delete_model_after),
            safe_roots=safe_delete_roots,
        )

    case_entries: dict[str, dict] = {}
    for case in cases:
        if case.case_id in case_entries:
            raise ValueError(f"Duplicate case_id {case.case_id!r}")
        raw_pred = predictor(case)
        action, embedding = _coerce_prediction(case, raw_pred)
        entry: dict[str, Any] = {
            "case": case.to_dict(),
            "prediction": action.to_dict(),
        }
        if embedding is not None:
            entry["embedding"] = embedding
        case_entries[case.case_id] = entry

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "model_quant": model_quant,
        "execution_policy": dict(GOLDEN_EXECUTION_POLICY),
        "total_cases": len(case_entries),
        "embedding_baseline_rel_l2": embedding_baseline_rel_l2,
        "cases": case_entries,
    }

    out_file.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(
        prefix=".golden-",
        suffix=".json.tmp",
        dir=str(out_file.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp_path, out_file)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if safe_delete_target is not None:
        safe_delete_target.unlink()

    return manifest


def load_golden_targets(path: Path) -> dict:
    """Load and validate a golden targets manifest JSON file."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Golden manifest must be a JSON object")
    for required in ("model_quant", "cases", "embedding_baseline_rel_l2"):
        if required not in data:
            raise ValueError(f"Golden manifest missing required key {required!r}")
    if not isinstance(data["cases"], dict):
        raise ValueError("Golden manifest 'cases' must be an object keyed by case_id")

    for case_id, entry in data["cases"].items():
        if not isinstance(entry, dict) or "prediction" not in entry:
            raise ValueError(f"Golden case {case_id!r} missing 'prediction'")
        GuiAction.from_dict(entry["prediction"])
        if "case" in entry:
            ParityScreenshotCase.from_dict(entry["case"])
    return data


def extract_golden_predictions(manifest: dict) -> dict[str, GuiAction]:
    """Extract validated `case_id -> GuiAction` map from a golden manifest."""
    return {
        case_id: GuiAction.from_dict(entry["prediction"])
        for case_id, entry in manifest["cases"].items()
    }


def extract_golden_embeddings(
    manifest: dict,
    cases: list[ParityScreenshotCase] | None = None,
) -> list[list[float]] | None:
    """Extract ordered embeddings from a golden manifest if all cases include them."""
    ordered_ids = (
        [c.case_id for c in cases]
        if cases is not None
        else list(manifest["cases"].keys())
    )
    if not ordered_ids:
        return None
    vecs: list[list[float]] = []
    for cid in ordered_ids:
        entry = manifest["cases"].get(cid, {})
        vec = entry.get("embedding")
        if vec is None:
            return None
        vecs.append([float(x) for x in vec])
    return vecs
