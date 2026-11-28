"""Offline numerical & task-level parity harness for Gate G3 (`parity/`).

Python 3.14 stdlib only. Evaluates candidate quantizations/runtimes against
offline CPU-mmap `UD-Q8_K_XL` golden targets (`>= 98%` click-target agreement
across 50 synthetic 1080p screenshots + `0` regressions across 60 runs of
`brain.toolcall_harness`) alongside a non-blocking `<= 1.25x` embedding drift
canary.
"""
from __future__ import annotations

from parity.dataset import (
    CATEGORIES,
    DATASET_HEIGHT,
    DATASET_WIDTH,
    ParityScreenshotCase,
    build_synthetic_dataset,
    synthesize_placeholder_png,
)
from parity.golden import (
    GOLDEN_EXECUTION_POLICY,
    GOLDEN_MODEL_QUANT,
    extract_golden_embeddings,
    extract_golden_predictions,
    generate_golden_targets,
    load_golden_targets,
)
from parity.scorer import (
    CANARY_MATH_NOTE,
    cosine_similarity,
    evaluate_embedding_canary,
    evaluate_g3_parity,
    max_abs_error,
    relative_l2_error,
    score_click_parity,
    score_toolcall_parity,
)

_RUN_PARITY_EXPORTS = frozenset(
    {
        "DEFAULT_TOOLCALL_ATTEMPTS_PER_TASK",
        "TOOLCALL_TASKS",
        "main",
        "make_mock_candidate_predictor",
        "make_mock_embeddings",
        "make_mock_golden_predictor",
        "make_mock_toolcall_results",
        "render_parity_report",
        "run_parity_suite",
        "run_toolcall_comparison",
    }
)


def __getattr__(name: str):
    if name in _RUN_PARITY_EXPORTS:
        from parity import run_parity as _rp

        return getattr(_rp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CANARY_MATH_NOTE",
    "CATEGORIES",
    "DATASET_HEIGHT",
    "DATASET_WIDTH",
    "DEFAULT_TOOLCALL_ATTEMPTS_PER_TASK",
    "GOLDEN_EXECUTION_POLICY",
    "GOLDEN_MODEL_QUANT",
    "ParityScreenshotCase",
    "TOOLCALL_TASKS",
    "build_synthetic_dataset",
    "cosine_similarity",
    "evaluate_embedding_canary",
    "evaluate_g3_parity",
    "extract_golden_embeddings",
    "extract_golden_predictions",
    "generate_golden_targets",
    "load_golden_targets",
    "main",
    "make_mock_candidate_predictor",
    "make_mock_embeddings",
    "make_mock_golden_predictor",
    "make_mock_toolcall_results",
    "max_abs_error",
    "relative_l2_error",
    "render_parity_report",
    "run_parity_suite",
    "run_toolcall_comparison",
    "score_click_parity",
    "score_toolcall_parity",
    "synthesize_placeholder_png",
]
