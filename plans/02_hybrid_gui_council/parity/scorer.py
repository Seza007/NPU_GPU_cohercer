"""Gate G3 scorers and embedding drift canary for parity/.

Python 3.14 stdlib only.

Binding Task-Level Parity Gate (G3):
  1. Click-target accuracy >= 98% (>= 49/50) vs UD-Q8_K_XL golden set.
  2. Tool-call integrity: 0 regressions across 60 runs of brain.toolcall_harness.

Embedding Deviation Regression Canary (Non-blocking telemetry, NOT a fixed 0.999 gate):
  For unit-normalized (or equal-norm) embeddings with relative L2 error
  r = ||a - b||_2 / ||b||_2, the exact geometric relationship is
      ||a - b||_2^2 = ||a||_2^2 + ||b||_2^2 - 2 ||a||_2 ||b||_2 cos(theta)
  so for ||a||_2 ~= ||b||_2:
      cos(theta) ~= 1 - r^2 / 2.
  At r = 0.06 (well within healthy 4-bit / GPU BF16 quantization error),
      cos(theta) ~= 1 - 0.06^2 / 2 = 0.9982 < 0.999.
  Therefore a naive fixed `cos >= 0.999` gate would falsely reject valid 4-bit
  models. We track embedding deviation purely as a relative drift canary
  (`mean_rel_l2 <= baseline_rel_l2 * 1.25`) over a previously passed baseline.
"""
from __future__ import annotations

import math
from typing import Sequence

from common.gui_schemas import GuiAction, ParitySummary
from parity.dataset import ParityScreenshotCase

CANARY_MATH_NOTE = (
    "Non-blocking drift canary: r=0.06 yields cos ~= 1 - r^2/2 = 0.9982 (< 0.999), "
    "so fixed cos >= 0.999 is invalid as an adoption gate; only drift > 1.25x "
    "over a recorded passing baseline triggers a canary re-verification warning."
)


def _validate_vector_pair(
    a: Sequence[float],
    b: Sequence[float],
) -> tuple[list[float], list[float]]:
    if len(a) != len(b):
        raise ValueError(f"Vector length mismatch: {len(a)} vs {len(b)}")
    if len(a) == 0:
        raise ValueError("Vectors must be non-empty")
    va = [float(x) for x in a]
    vb = [float(y) for y in b]
    if not all(math.isfinite(x) for x in va) or not all(math.isfinite(y) for y in vb):
        raise ValueError("Vectors must contain only finite numbers")
    return va, vb


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length non-zero vectors."""
    va, vb = _validate_vector_pair(a, b)
    dot = math.fsum(x * y for x, y in zip(va, vb))
    norm_a = math.sqrt(math.fsum(x * x for x in va))
    norm_b = math.sqrt(math.fsum(y * y for y in vb))
    if norm_a == 0.0 or norm_b == 0.0:
        raise ValueError("cosine_similarity is undefined for zero-norm vectors")
    cos = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, cos))


def relative_l2_error(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute relative L2 error ||a - b||_2 / ||b||_2 against reference `b`."""
    va, vb = _validate_vector_pair(a, b)
    norm_b = math.sqrt(math.fsum(y * y for y in vb))
    if norm_b == 0.0:
        raise ValueError("relative_l2_error requires a non-zero reference vector b")
    diff_norm = math.sqrt(math.fsum((x - y) ** 2 for x, y in zip(va, vb)))
    return diff_norm / norm_b


def max_abs_error(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute L-infinity max(|a_i - b_i|) error between two vectors."""
    va, vb = _validate_vector_pair(a, b)
    return max(abs(x - y) for x, y in zip(va, vb))


def score_click_parity(
    cases: list[ParityScreenshotCase],
    predictions: dict[str, GuiAction],
    *,
    min_agreement: float = 0.98,
) -> dict:
    """Score click-target parity across synthetic screenshot cases (G3 binding gate)."""
    if not (0.0 <= min_agreement <= 1.0):
        raise ValueError("min_agreement must be in [0.0, 1.0]")

    matches = 0
    misses: list[dict] = []
    by_category: dict[str, dict[str, int]] = {}

    for case in cases:
        cat_stats = by_category.setdefault(case.category, {"total": 0, "matches": 0})
        cat_stats["total"] += 1

        pred = predictions.get(case.case_id)
        if pred is None:
            misses.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "reason": "missing_prediction",
                    "expected_action": case.expected_action,
                    "predicted_action": None,
                    "x": None,
                    "y": None,
                    "target_box": case.target_box,
                }
            )
            continue

        if pred.action != case.expected_action:
            misses.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "reason": "action_mismatch",
                    "expected_action": case.expected_action,
                    "predicted_action": pred.action,
                    "x": pred.x,
                    "y": pred.y,
                    "target_box": case.target_box,
                }
            )
            continue

        if pred.x is None or pred.y is None or not case.target_box.contains(pred.x, pred.y):
            misses.append(
                {
                    "case_id": case.case_id,
                    "category": case.category,
                    "reason": "outside_target_box",
                    "expected_action": case.expected_action,
                    "predicted_action": pred.action,
                    "x": pred.x,
                    "y": pred.y,
                    "target_box": case.target_box,
                }
            )
            continue

        matches += 1
        cat_stats["matches"] += 1

    total = len(cases)
    agreement = (matches / total) if total else 0.0
    passed = total > 0 and (agreement + 1e-12) >= min_agreement

    return {
        "total": total,
        "matches": matches,
        "agreement": agreement,
        "min_agreement": min_agreement,
        "misses": misses,
        "by_category": by_category,
        "passed": passed,
    }


def _extract_run_passed(entry: dict) -> bool:
    if "passed" in entry:
        return bool(entry["passed"])
    if "success" in entry:
        return bool(entry["success"])
    if "ok" in entry:
        return bool(entry["ok"])
    if "error" in entry:
        return entry["error"] is None
    return bool(entry)


def _extract_tool_name(entry: dict) -> str | None:
    if "tool_name" in entry:
        return entry["tool_name"]
    if "tool" in entry:
        return entry["tool"]
    return None


def _extract_tool_args(entry: dict) -> dict | None:
    if "arguments" in entry:
        return entry["arguments"]
    if "args" in entry:
        return entry["args"]
    return None


def score_toolcall_parity(
    candidate_results: list[dict],
    golden_results: list[dict],
    *,
    expected_runs: int = 60,
) -> dict:
    """Verify 0 schema/argument/execution regressions across 60 tool-call runs."""
    if expected_runs < 1:
        raise ValueError("expected_runs must be >= 1")

    regressions = 0
    details: list[dict] = []

    paired = min(len(candidate_results), len(golden_results))
    for idx in range(paired):
        cand = candidate_results[idx]
        gold = golden_results[idx]
        reasons: list[str] = []

        if cand.get("schema_valid") is False:
            reasons.append("schema_invalid")

        gold_ok = _extract_run_passed(gold)
        cand_ok = _extract_run_passed(cand)
        if gold_ok and not cand_ok:
            reasons.append("execution_failed_vs_golden")
        elif not cand_ok:
            reasons.append("execution_failed")

        if "task" in cand and "task" in gold and cand["task"] != gold["task"]:
            reasons.append(f"task_mismatch:{cand['task']}!={gold['task']}")

        cand_tool = _extract_tool_name(cand)
        gold_tool = _extract_tool_name(gold)
        if cand_tool is not None and gold_tool is not None and cand_tool != gold_tool:
            reasons.append(f"tool_mismatch:{cand_tool}!={gold_tool}")

        cand_args = _extract_tool_args(cand)
        gold_args = _extract_tool_args(gold)
        if cand_args is not None and gold_args is not None and cand_args != gold_args:
            reasons.append("arguments_mismatch")

        if "tool_calls" in cand and "tool_calls" in gold:
            if cand["tool_calls"] != gold["tool_calls"]:
                reasons.append("tool_calls_mismatch")

        if reasons:
            regressions += 1
            details.append(
                {
                    "run_index": idx,
                    "task": cand.get("task") or gold.get("task"),
                    "reasons": reasons,
                }
            )

    count_mismatch = (
        len(candidate_results) != expected_runs
        or len(golden_results) != expected_runs
    )
    if count_mismatch:
        details.append(
            {
                "run_index": None,
                "task": None,
                "reasons": [
                    f"run_count_mismatch:cand={len(candidate_results)},gold={len(golden_results)},expected={expected_runs}"
                ],
            }
        )

    passed = (not count_mismatch) and regressions == 0

    return {
        "expected_runs": expected_runs,
        "candidate_runs": len(candidate_results),
        "golden_runs": len(golden_results),
        "regressions": regressions,
        "details": details,
        "passed": passed,
    }


def evaluate_embedding_canary(
    candidate_vecs: list[list[float]],
    golden_vecs: list[list[float]],
    *,
    baseline_rel_l2: float | None = None,
    drift_multiplier: float = 1.25,
) -> dict:
    """Evaluate non-blocking embedding drift canary vs golden CPU F16 vectors.

    Never applies a fixed cosine >= 0.999 adoption threshold (since r = 0.06
    implies cos ~= 1 - r^2/2 = 0.9982). Sets `canary_regression=True` only when
    `baseline_rel_l2` is provided and `mean_rel_l2 > baseline_rel_l2 * drift_multiplier`.
    """
    if drift_multiplier <= 0.0:
        raise ValueError("drift_multiplier must be positive")
    if baseline_rel_l2 is not None and baseline_rel_l2 < 0.0:
        raise ValueError("baseline_rel_l2 must be non-negative")
    if len(candidate_vecs) != len(golden_vecs):
        raise ValueError(
            f"Embedding vector count mismatch: {len(candidate_vecs)} vs {len(golden_vecs)}"
        )

    if not candidate_vecs:
        drift_limit = (
            baseline_rel_l2 * drift_multiplier
            if baseline_rel_l2 is not None
            else None
        )
        return {
            "count": 0,
            "mean_rel_l2": None,
            "max_rel_l2": None,
            "mean_cosine": None,
            "min_cosine": None,
            "max_abs": None,
            "baseline_rel_l2": baseline_rel_l2,
            "drift_multiplier": drift_multiplier,
            "drift_limit": drift_limit,
            "canary_regression": False,
            "canary_passed": True,
            "note": CANARY_MATH_NOTE,
        }

    rel_l2s: list[float] = []
    cosines: list[float] = []
    max_abs_errs: list[float] = []

    for cand, gold in zip(candidate_vecs, golden_vecs):
        rel_l2s.append(relative_l2_error(cand, gold))
        cosines.append(cosine_similarity(cand, gold))
        max_abs_errs.append(max_abs_error(cand, gold))

    mean_rel_l2 = math.fsum(rel_l2s) / len(rel_l2s)
    max_rel_l2 = max(rel_l2s)
    mean_cosine = math.fsum(cosines) / len(cosines)
    min_cosine = min(cosines)
    max_abs = max(max_abs_errs)

    drift_limit = (
        baseline_rel_l2 * drift_multiplier
        if baseline_rel_l2 is not None
        else None
    )
    canary_regression = bool(drift_limit is not None and mean_rel_l2 > drift_limit)

    return {
        "count": len(candidate_vecs),
        "mean_rel_l2": mean_rel_l2,
        "max_rel_l2": max_rel_l2,
        "mean_cosine": mean_cosine,
        "min_cosine": min_cosine,
        "max_abs": max_abs,
        "baseline_rel_l2": baseline_rel_l2,
        "drift_multiplier": drift_multiplier,
        "drift_limit": drift_limit,
        "canary_regression": canary_regression,
        "canary_passed": not canary_regression,
        "note": CANARY_MATH_NOTE,
    }


def evaluate_g3_parity(
    cases: list[ParityScreenshotCase],
    predictions: dict[str, GuiAction],
    candidate_tool_results: list[dict],
    golden_tool_results: list[dict],
    *,
    candidate_vecs: list[list[float]] | None = None,
    golden_vecs: list[list[float]] | None = None,
    baseline_rel_l2: float | None = None,
    min_click_agreement: float = 0.98,
    expected_tool_runs: int = 60,
    drift_multiplier: float = 1.25,
    notes: list[str] | None = None,
) -> ParitySummary:
    """Combine click parity, 60-run tool-call parity, and embedding canary into ParitySummary."""
    click_res = score_click_parity(
        cases,
        predictions,
        min_agreement=min_click_agreement,
    )
    tool_res = score_toolcall_parity(
        candidate_tool_results,
        golden_tool_results,
        expected_runs=expected_tool_runs,
    )

    if candidate_vecs is not None or golden_vecs is not None:
        if candidate_vecs is None or golden_vecs is None:
            raise ValueError("Both candidate_vecs and golden_vecs must be provided together")
        canary_res = evaluate_embedding_canary(
            candidate_vecs,
            golden_vecs,
            baseline_rel_l2=baseline_rel_l2,
            drift_multiplier=drift_multiplier,
        )
    else:
        canary_res = {
            "mean_rel_l2": None,
            "mean_cosine": None,
            "canary_passed": True,
            "canary_regression": False,
        }

    task_gate_passed = bool(click_res["passed"] and tool_res["passed"])

    summary_notes = list(notes or [])
    if not click_res["passed"]:
        summary_notes.append(
            f"Click parity {click_res['matches']}/{click_res['total']} "
            f"({click_res['agreement']:.1%}) below {min_click_agreement:.1%} threshold."
        )
    if not tool_res["passed"]:
        summary_notes.append(
            f"Tool-call parity failed: {tool_res['regressions']} regressions "
            f"(cand={tool_res['candidate_runs']}, gold={tool_res['golden_runs']}, "
            f"expected={expected_tool_runs})."
        )
    if not canary_res["canary_passed"]:
        summary_notes.append(
            f"Embedding canary drift exceeded {drift_multiplier:.2f}x baseline "
            f"(mean_rel_l2={canary_res['mean_rel_l2']:.4f} vs baseline={baseline_rel_l2})."
        )

    return ParitySummary(
        total_screenshots=click_res["total"],
        click_matches=click_res["matches"],
        click_agreement=click_res["agreement"],
        tool_runs=tool_res["candidate_runs"],
        tool_regressions=tool_res["regressions"],
        task_gate_passed=task_gate_passed,
        embedding_rel_l2=canary_res["mean_rel_l2"],
        embedding_cosine=canary_res["mean_cosine"],
        canary_baseline_rel_l2=baseline_rel_l2,
        canary_passed=bool(canary_res["canary_passed"]),
        notes=summary_notes,
    )
