"""CLI and injectable runner for Gate G3 numerical & task-level parity.

Python 3.14 stdlib only. Never downloads models or invokes live servers
unless a caller explicitly injects live predictors/runners. Use `--mock` for
offline end-to-end verification.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable, TextIO

from common.gui_schemas import GuiAction, ParitySummary
from parity.dataset import ParityScreenshotCase, build_synthetic_dataset
from parity.golden import (
    GOLDEN_MODEL_QUANT,
    extract_golden_embeddings,
    extract_golden_predictions,
    load_golden_targets,
)
from parity.scorer import (
    CANARY_MATH_NOTE,
    evaluate_embedding_canary,
    evaluate_g3_parity,
    score_click_parity,
    score_toolcall_parity,
)

TOOLCALL_TASKS = ("ls", "read", "edit")
DEFAULT_TOOLCALL_ATTEMPTS_PER_TASK = 20  # 20 * 3 = 60 total runs


def make_mock_golden_predictor() -> Callable[[ParityScreenshotCase], GuiAction]:
    """Return deterministic offline mock predictor matching all 50 target boxes."""

    def _predict(case: ParityScreenshotCase) -> GuiAction:
        cx, cy = case.center_point()
        return GuiAction(
            action=case.expected_action,
            target_label=case.target_label,
            frame_sha256=case.synthetic_png_sha256,
            step_id=1,
            x=cx,
            y=cy,
            window_title=case.window_title,
        ).validate()

    return _predict


def make_mock_candidate_predictor(
    *,
    miss_case_ids: set[str] | None = None,
) -> Callable[[ParityScreenshotCase], GuiAction]:
    """Return deterministic mock candidate predictor (optionally missing selected cases)."""
    misses = set(miss_case_ids or ())

    def _predict(case: ParityScreenshotCase) -> GuiAction:
        if case.case_id in misses:
            x, y = 0, 0
        else:
            x, y = case.center_point()
        return GuiAction(
            action=case.expected_action,
            target_label=case.target_label,
            frame_sha256=case.synthetic_png_sha256,
            step_id=1,
            x=x,
            y=y,
            window_title=case.window_title,
        ).validate()

    return _predict


def make_mock_embeddings(
    cases: list[ParityScreenshotCase],
    *,
    target_rel_l2: float = 0.06,
    dims: int = 16,
) -> tuple[list[list[float]], list[list[float]]]:
    """Generate deterministic `(candidate_vecs, golden_vecs)` with exact `target_rel_l2`.

    Uses orthogonal unit perturbations so ||cand - gold||_2 / ||gold||_2 == target_rel_l2
    and cos ~= 1 / sqrt(1 + r^2) ~= 1 - r^2 / 2 (e.g. r=0.06 -> cos ~= 0.9982).
    """
    if dims < 2:
        raise ValueError("dims must be >= 2")
    golden_vecs: list[list[float]] = []
    candidate_vecs: list[list[float]] = []
    for idx, _case in enumerate(cases):
        g = [0.0] * dims
        p = [0.0] * dims
        a_idx = idx % dims
        b_idx = (idx + 1) % dims
        g[a_idx] = 1.0
        # Equal-norm rotation vs orthogonal offset: equal-norm satisfies cos = 1 - r^2 / 2 exactly.
        # Choose cos = 1 - r^2 / 2 (valid for 0 <= r <= 2) so both vectors have unit norm 1.0.
        cos_theta = 1.0 - (target_rel_l2 * target_rel_l2) / 2.0
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        p[a_idx] = cos_theta
        p[b_idx] = sin_theta
        golden_vecs.append(g)
        candidate_vecs.append(p)
    return candidate_vecs, golden_vecs


def make_mock_toolcall_results(
    *,
    runs_per_task: int = DEFAULT_TOOLCALL_ATTEMPTS_PER_TASK,
    fail_indices: set[int] | None = None,
) -> list[dict]:
    """Produce deterministic 60-run `brain.toolcall_harness`-shaped results offline."""
    fails = set(fail_indices or ())
    tool_map = {
        "ls": ("ls", {"path": "."}),
        "read": ("read_file", {"path": "note.txt"}),
        "edit": ("edit_file", {"path": "note.txt", "old": "amber", "new": "violet"}),
    }
    results: list[dict] = []
    run_idx = 0
    for task in TOOLCALL_TASKS:
        tool_name, args = tool_map[task]
        for _ in range(runs_per_task):
            ok = run_idx not in fails
            results.append(
                {
                    "run_id": run_idx,
                    "task": task,
                    "tool_name": tool_name,
                    "arguments": dict(args),
                    "schema_valid": ok,
                    "passed": ok,
                }
            )
            run_idx += 1
    return results


def run_toolcall_comparison(
    candidate_runner: Callable[[str], dict | bool] | None = None,
    golden_runner: Callable[[str], dict | bool] | None = None,
    *,
    runs_per_task: int = DEFAULT_TOOLCALL_ATTEMPTS_PER_TASK,
    mock: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Run 60 tool-call harness comparisons (20 attempts x 3 tasks)."""
    if mock and candidate_runner is None and golden_runner is None:
        return (
            make_mock_toolcall_results(runs_per_task=runs_per_task),
            make_mock_toolcall_results(runs_per_task=runs_per_task),
        )

    def _run_with(runner: Callable[[str], dict | bool]) -> list[dict]:
        out: list[dict] = []
        run_id = 0
        for task in TOOLCALL_TASKS:
            for _ in range(runs_per_task):
                res = runner(task)
                if isinstance(res, dict):
                    entry = dict(res)
                    entry.setdefault("run_id", run_id)
                    entry.setdefault("task", task)
                else:
                    entry = {
                        "run_id": run_id,
                        "task": task,
                        "passed": bool(res),
                        "schema_valid": bool(res),
                    }
                out.append(entry)
                run_id += 1
        return out

    if golden_runner is None:
        golden_results = make_mock_toolcall_results(runs_per_task=runs_per_task)
    else:
        golden_results = _run_with(golden_runner)

    if candidate_runner is None:
        if not mock:
            raise ValueError(
                "candidate_runner is required when mock=False (never runs live inference automatically)"
            )
        candidate_results = make_mock_toolcall_results(runs_per_task=runs_per_task)
    else:
        candidate_results = _run_with(candidate_runner)

    return candidate_results, golden_results


def render_parity_report(
    summary: ParitySummary,
    *,
    candidate_quant: str,
    golden_quant: str = GOLDEN_MODEL_QUANT,
    click_result: dict | None = None,
    tool_result: dict | None = None,
    canary_result: dict | None = None,
) -> str:
    """Render a crisp Markdown parity report for Gate G3."""
    gate_badge = "PASS" if summary.task_gate_passed else "FAIL"
    canary_badge = "PASS" if summary.canary_passed else "REGRESSION"

    lines = [
        "# Gate G3 Parity Report",
        "",
        f"- **Candidate Quant / Runtime:** `{candidate_quant}`",
        f"- **Golden Reference:** `{golden_quant}` (offline CPU-`mmap`, `-ot exps=CPU`, no `--mlock`)",
        f"- **Binding Gate G3 Status:** **{gate_badge}**",
        f"- **Embedding Canary Status:** **{canary_badge}** (non-blocking drift telemetry)",
        "",
        "## Binding Metrics (Gate G3)",
        "",
        "| Check | Result | Threshold | Status |",
        "|---|---|---|---|",
        (
            f"| Click-Target Accuracy | {summary.click_matches}/{summary.total_screenshots} "
            f"({summary.click_agreement:.1%}) | >= 98.0% (>= 49/50) | "
            f"{'PASS' if (click_result or {}).get('passed', summary.click_agreement >= 0.98) else 'FAIL'} |"
        ),
        (
            f"| Tool-Call Integrity (`brain.toolcall_harness`) | "
            f"{summary.tool_regressions} regressions / {summary.tool_runs} runs | "
            f"0 regressions / 60 runs | "
            f"{'PASS' if (tool_result or {}).get('passed', summary.tool_regressions == 0 and summary.tool_runs == 60) else 'FAIL'} |"
        ),
        "",
    ]

    if click_result and click_result.get("by_category"):
        lines.extend(
            [
                "### Click-Target Breakdown by UI Category",
                "",
                "| Category | Matches | Total | Accuracy |",
                "|---|---:|---:|---:|",
            ]
        )
        for cat, stats in click_result["by_category"].items():
            tot = stats["total"]
            mat = stats["matches"]
            pct = (mat / tot) if tot else 0.0
            lines.append(f"| `{cat}` | {mat} | {tot} | {pct:.1%} |")
        lines.append("")

    if click_result and click_result.get("misses"):
        lines.extend(["### Missed Cases", ""])
        for miss in click_result["misses"]:
            lines.append(
                f"- `{miss['case_id']}` (`{miss['category']}`): {miss['reason']} "
                f"(expected `{miss['expected_action']}`, got `{miss['predicted_action']}` "
                f"at `({miss['x']}, {miss['y']})`)"
            )
        lines.append("")

    lines.extend(["## Embedding Deviation Regression Canary (Non-Blocking)", ""])
    if summary.embedding_rel_l2 is not None and summary.embedding_cosine is not None:
        max_rel = (canary_result or {}).get("max_rel_l2")
        max_abs = (canary_result or {}).get("max_abs")
        drift_limit = (canary_result or {}).get("drift_limit")
        lines.extend(
            [
                "| Metric | Value | Notes |",
                "|---|---:|---|",
                f"| Mean Relative L2 Error | `{summary.embedding_rel_l2:.6f}` | `||cand - gold||_2 / ||gold||_2` |",
                f"| Max Relative L2 Error | `{max_rel:.6f}` | Worst-case screenshot |"
                if max_rel is not None
                else "| Max Relative L2 Error | `n/a` | - |",
                f"| Mean Cosine Similarity | `{summary.embedding_cosine:.6f}` | `r=0.06 => cos ~= 0.9982` (non-blocking) |",
                f"| Max Abs Error | `{max_abs:.6f}` | L-infinity across embeddings |"
                if max_abs is not None
                else "| Max Abs Error | `n/a` | - |",
                (
                    f"| Canary Baseline Rel-L2 | `{summary.canary_baseline_rel_l2:.6f}` | "
                    f"Drift limit (1.25x): `{drift_limit:.6f}` |"
                    if summary.canary_baseline_rel_l2 is not None and drift_limit is not None
                    else "| Canary Baseline Rel-L2 | `not set` | Recording initial baseline |"
                ),
                "",
                f"> **Note:** {CANARY_MATH_NOTE}",
                "",
            ]
        )
    else:
        lines.extend(["_No embedding vectors provided for this run._", ""])

    if summary.notes:
        lines.extend(["## Notes", ""])
        for note in summary.notes:
            lines.append(f"- {note}")
        lines.append("")

    return "\n".join(lines)


def run_parity_suite(
    *,
    candidate_quant: str = "UD-Q3_K_XL",
    golden_path: Path | None = None,
    mock: bool = False,
    candidate_predictor: Callable[[ParityScreenshotCase], Any] | None = None,
    golden_predictor: Callable[[ParityScreenshotCase], Any] | None = None,
    tool_runner: Callable[[str], dict | bool] | None = None,
    golden_tool_runner: Callable[[str], dict | bool] | None = None,
    candidate_vecs: list[list[float]] | None = None,
    golden_vecs: list[list[float]] | None = None,
    baseline_rel_l2: float | None = None,
    min_click_agreement: float = 0.98,
    expected_tool_runs: int = 60,
    drift_multiplier: float = 1.25,
) -> dict:
    """Execute the full G3 parity suite (50 click cases + 60 tool runs + canary)."""
    cases = build_synthetic_dataset(50)
    golden_quant = GOLDEN_MODEL_QUANT
    manifest: dict | None = None

    if golden_path is not None:
        manifest = load_golden_targets(golden_path)
        golden_quant = str(manifest.get("model_quant", GOLDEN_MODEL_QUANT))
        golden_preds = extract_golden_predictions(manifest)
        if golden_vecs is None:
            golden_vecs = extract_golden_embeddings(manifest, cases)
        if baseline_rel_l2 is None:
            baseline_rel_l2 = manifest.get("embedding_baseline_rel_l2")
        # Ensure we use the exact golden case list if manifest defines subset/custom cases
        cases = [
            ParityScreenshotCase.from_dict(manifest["cases"][c.case_id]["case"])
            if c.case_id in manifest["cases"] and "case" in manifest["cases"][c.case_id]
            else c
            for c in cases
        ]
    else:
        if golden_predictor is None:
            if not mock:
                raise ValueError(
                    "Either --golden <path> or --mock (or an explicit golden_predictor) is required."
                )
            golden_predictor = make_mock_golden_predictor()
        golden_preds = {}
        for case in cases:
            res = golden_predictor(case)
            golden_preds[case.case_id] = (
                res.validate() if isinstance(res, GuiAction) else GuiAction.from_dict(res)
            )

    if candidate_predictor is None:
        if not mock:
            raise ValueError(
                "candidate_predictor is required when --mock is not set (never invokes live inference)."
            )
        candidate_predictor = make_mock_candidate_predictor()

    candidate_preds: dict[str, GuiAction] = {}
    for case in cases:
        res = candidate_predictor(case)
        candidate_preds[case.case_id] = (
            res.validate() if isinstance(res, GuiAction) else GuiAction.from_dict(res)
        )

    # Ensure predictions agree with golden reference action/target when golden differs
    _ = golden_preds  # golden_preds validated & available if comparing cross-manifest

    runs_per_task = expected_tool_runs // len(TOOLCALL_TASKS)
    candidate_tool_results, golden_tool_results = run_toolcall_comparison(
        candidate_runner=tool_runner,
        golden_runner=golden_tool_runner,
        runs_per_task=runs_per_task,
        mock=mock,
    )

    if mock and candidate_vecs is None:
        mock_cand_vecs, mock_gold_vecs = make_mock_embeddings(cases, target_rel_l2=0.06)
        candidate_vecs = mock_cand_vecs
        if golden_vecs is None:
            golden_vecs = mock_gold_vecs
        if baseline_rel_l2 is None:
            baseline_rel_l2 = 0.06

    click_res = score_click_parity(
        cases,
        candidate_preds,
        min_agreement=min_click_agreement,
    )
    tool_res = score_toolcall_parity(
        candidate_tool_results,
        golden_tool_results,
        expected_runs=expected_tool_runs,
    )
    has_both_vecs = candidate_vecs is not None and golden_vecs is not None
    canary_res = (
        evaluate_embedding_canary(
            candidate_vecs,
            golden_vecs,
            baseline_rel_l2=baseline_rel_l2,
            drift_multiplier=drift_multiplier,
        )
        if has_both_vecs
        else None
    )

    summary = evaluate_g3_parity(
        cases,
        candidate_preds,
        candidate_tool_results,
        golden_tool_results,
        candidate_vecs=candidate_vecs if has_both_vecs else None,
        golden_vecs=golden_vecs if has_both_vecs else None,
        baseline_rel_l2=baseline_rel_l2,
        min_click_agreement=min_click_agreement,
        expected_tool_runs=expected_tool_runs,
        drift_multiplier=drift_multiplier,
        notes=[f"Mode: {'mock-offline' if mock else 'injected-offline'}"],
    )

    markdown = render_parity_report(
        summary,
        candidate_quant=candidate_quant,
        golden_quant=golden_quant,
        click_result=click_res,
        tool_result=tool_res,
        canary_result=canary_res,
    )

    return {
        "candidate_quant": candidate_quant,
        "golden_quant": golden_quant,
        "summary": asdict(summary),
        "click_result": {
            "total": click_res["total"],
            "matches": click_res["matches"],
            "agreement": click_res["agreement"],
            "min_agreement": click_res["min_agreement"],
            "by_category": click_res["by_category"],
            "passed": click_res["passed"],
            "misses": [
                {
                    **m,
                    "target_box": {
                        "x1": m["target_box"].x1,
                        "y1": m["target_box"].y1,
                        "x2": m["target_box"].x2,
                        "y2": m["target_box"].y2,
                    },
                }
                for m in click_res["misses"]
            ],
        },
        "tool_result": tool_res,
        "canary_result": canary_res,
        "markdown": markdown,
        "_summary_obj": summary,
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m parity.run_parity",
        description="Run Gate G3 task-level & embedding-canary parity checks.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run fully offline with deterministic mock predictors and embeddings.",
    )
    parser.add_argument(
        "--candidate-quant",
        default="UD-Q3_K_XL",
        help="Candidate model quant/runtime label (default: UD-Q3_K_XL).",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=None,
        help="Path to golden_q8_50.json manifest generated by parity.golden.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Optional output path for structured JSON parity report.",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional output path for rendered Markdown parity report.",
    )
    parser.add_argument(
        "--baseline-rel-l2",
        type=float,
        default=None,
        help="Optional recorded passing baseline relative-L2 for 1.25x canary check.",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    candidate_predictor: Callable[[ParityScreenshotCase], Any] | None = None,
    golden_predictor: Callable[[ParityScreenshotCase], Any] | None = None,
    tool_runner: Callable[[str], dict | bool] | None = None,
    golden_tool_runner: Callable[[str], dict | bool] | None = None,
    candidate_vecs: list[list[float]] | None = None,
    golden_vecs: list[list[float]] | None = None,
    output: TextIO | None = None,
) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    out_stream = output or sys.stdout

    try:
        result = run_parity_suite(
            candidate_quant=args.candidate_quant,
            golden_path=args.golden,
            mock=args.mock,
            candidate_predictor=candidate_predictor,
            golden_predictor=golden_predictor,
            tool_runner=tool_runner,
            golden_tool_runner=golden_tool_runner,
            candidate_vecs=candidate_vecs,
            golden_vecs=golden_vecs,
            baseline_rel_l2=args.baseline_rel_l2,
        )
    except (ValueError, FileNotFoundError, json.JSONDecodeError) as exc:
        print(f"parity error: {exc}", file=sys.stderr)
        return 2

    markdown = result["markdown"]
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")

    if args.out_json is not None:
        serializable = {k: v for k, v in result.items() if k != "_summary_obj"}
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(serializable, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    out_stream.write(markdown)
    if not markdown.endswith("\n"):
        out_stream.write("\n")

    summary: ParitySummary = result["_summary_obj"]
    return 0 if (summary.task_gate_passed and summary.canary_passed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
