"""Phase 3/5 Sequential Disk Planning, Option B State Machine & Option 3 Governance (stdlib only).

Implements plan.md governance rules:
- §3.2 Disk Reclamation & Sequential Artifact Lifecycle (Rule S vs Rule C)
- §5 / §7.2 Master Go/No-Go Decision Gates (Option B -> Option A / Option C / Phase 4)
- §7.1 Formal Closure of Bespoke Option 3 and external re-entry criteria
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
import sys

DEFAULT_PHASE1_ARTIFACTS: list[tuple[str, float]] = [
    ("swapfile", 8.00),
    ("UD-Q3_K_XL", 12.69),
    ("mmproj-F16.gguf", 0.60),
    ("UD-Q8_K_XL", 21.30),
    ("UD-IQ4_XS", 14.65),
    ("Inkling-2-Mini-NPU2", 16.09),
]


@dataclass(frozen=True)
class DiskBudgetPlan:
    """Feasibility and step-by-step schedule for Rule S vs Rule C disk planning."""

    free_gib: float
    safety_floor_gib: float
    recommended_rule: str
    rule_s_feasible: bool
    rule_c_feasible: bool
    rule_s_peak_active_gib: float
    rule_s_min_free_gib: float
    rule_s_required_free_gib: float
    rule_c_peak_active_gib: float
    rule_c_min_free_gib: float
    rule_c_required_free_gib: float
    q8_deletion_scheduled: bool
    steps: tuple[dict, ...]
    blocking_reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        data = asdict(self)
        data["steps"] = list(self.steps)
        data["blocking_reasons"] = list(self.blocking_reasons)
        return data


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number (got {value!r})")
    val = float(value)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative (got {value!r})")
    return val


def _is_swap_artifact(name: str) -> bool:
    return "swap" in name.lower()


def _is_mmproj_artifact(name: str) -> bool:
    return "mmproj" in name.lower()


def _is_q8_golden_artifact(name: str) -> bool:
    low = name.lower()
    return "ud-q8_k_xl" in low or "q8_k_xl" in low or "golden_q8" in low


def _is_gguf_quant_artifact(name: str) -> bool:
    low = name.lower()
    return any(tok in low for tok in ("gguf", "ud-q", "ud-iq", "q8_k_xl", "q4_k", "q3_k", "iq4_xs", "iq3_xxs"))


def plan_sequential_downloads(
    free_gib: float,
    artifacts: list[tuple[str, float]],
    *,
    safety_floor_gib: float = 10.0,
) -> dict:
    """Plan Rule S (sequential download -> test -> delete) vs Rule C (concurrent).

    Guarantees ``free_gib - active_gib >= safety_floor_gib`` at every feasible step
    and explicitly schedules deletion of ``UD-Q8_K_XL`` right after
    ``parity/golden_q8_50.json`` generation.
    """
    free = _validate_non_negative_float(free_gib, "free_gib")
    floor = _validate_non_negative_float(safety_floor_gib, "safety_floor_gib")

    cleaned: list[tuple[str, float]] = []
    for item in artifacts:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise ValueError(f"Each artifact must be a (name, size_gib) pair (got {item!r})")
        name, size = item
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Artifact name must be a non-empty string (got {name!r})")
        cleaned.append((name, _validate_non_negative_float(size, f"size_gib({name})")))

    rule_c_peak = round(sum(size for _, size in cleaned), 6)
    rule_c_min_free = round(free - rule_c_peak, 6)
    rule_c_required = round(rule_c_peak + floor, 6)
    rule_c_feasible = rule_c_min_free >= floor

    steps: list[dict] = []
    blocking_reasons: list[str] = []
    active = 0.0
    peak_active = 0.0
    min_free = round(free, 6)
    held_mmproj: list[tuple[str, float]] = []
    q8_deletion_scheduled = False

    def record_step(action: str, artifact: str, delta_gib: float, note: str) -> None:
        nonlocal active, peak_active, min_free
        active = round(max(0.0, active + delta_gib), 6)
        remaining = round(free - active, 6)
        within_floor = remaining >= floor
        peak_active = round(max(peak_active, active), 6)
        min_free = round(min(min_free, remaining), 6)
        idx = len(steps) + 1
        steps.append(
            {
                "step_index": idx,
                "action": action,
                "artifact": artifact,
                "delta_gib": round(delta_gib, 6),
                "active_gib": active,
                "remaining_free_gib": remaining,
                "within_safety_floor": within_floor,
                "note": note,
            }
        )
        if not within_floor and delta_gib > 0:
            blocking_reasons.append(
                f"Step {idx} ({action} {artifact}): active {active:.2f} GiB leaves "
                f"{remaining:.2f} GiB free < safety floor {floor:.2f} GiB"
            )

    for idx, (name, size) in enumerate(cleaned):
        has_later_gguf = any(_is_gguf_quant_artifact(n) for n, _ in cleaned[idx + 1 :])

        if _is_swap_artifact(name):
            record_step(
                "create",
                name,
                size,
                "Create persistent disk swapfile (kept active across phases)",
            )
            continue

        if _is_mmproj_artifact(name):
            record_step(
                "download",
                name,
                size,
                "Download shared GGUF vision projector",
            )
            if has_later_gguf:
                held_mmproj.append((name, size))
            else:
                record_step(
                    "test",
                    name,
                    0.0,
                    "Verify mmproj load on mainline llama.cpp",
                )
                record_step(
                    "delete",
                    name,
                    -size,
                    "Delete mmproj after standalone test",
                )
            continue

        if _is_q8_golden_artifact(name):
            record_step(
                "download",
                name,
                size,
                "Download UD-Q8_K_XL offline reference model",
            )
            record_step(
                "generate_golden",
                name,
                0.0,
                "Generate parity/golden_q8_50.json via offline CPU-mmap on 50 synthetic screenshots",
            )
            record_step(
                "delete",
                name,
                -size,
                "Delete UD-Q8_K_XL immediately after parity/golden_q8_50.json generation",
            )
            q8_deletion_scheduled = True
        else:
            record_step(
                "download",
                name,
                size,
                f"Download {name} for sequential evaluation",
            )
            record_step(
                "test",
                name,
                0.0,
                f"Benchmark and parity-check {name}",
            )
            record_step(
                "delete",
                name,
                -size,
                f"Delete {name} after evaluation before next download",
            )

        if held_mmproj and not has_later_gguf:
            for mm_name, mm_size in held_mmproj:
                record_step(
                    "delete",
                    mm_name,
                    -mm_size,
                    "Delete shared mmproj after GGUF evaluations complete",
                )
            held_mmproj.clear()

    if not cleaned and min_free < floor:
        blocking_reasons.append(
            f"Free disk {free:.2f} GiB is below safety floor {floor:.2f} GiB"
        )

    rule_s_feasible = len(blocking_reasons) == 0 and min_free >= floor
    rule_s_required = round(peak_active + floor, 6)

    if rule_c_feasible:
        recommended_rule = "Rule C"
    elif rule_s_feasible:
        recommended_rule = "Rule S"
    else:
        recommended_rule = "Blocked"

    plan = DiskBudgetPlan(
        free_gib=free,
        safety_floor_gib=floor,
        recommended_rule=recommended_rule,
        rule_s_feasible=rule_s_feasible,
        rule_c_feasible=rule_c_feasible,
        rule_s_peak_active_gib=peak_active,
        rule_s_min_free_gib=min_free,
        rule_s_required_free_gib=rule_s_required,
        rule_c_peak_active_gib=rule_c_peak,
        rule_c_min_free_gib=rule_c_min_free,
        rule_c_required_free_gib=rule_c_required,
        q8_deletion_scheduled=q8_deletion_scheduled,
        steps=tuple(steps),
        blocking_reasons=tuple(blocking_reasons),
    )
    return plan.to_dict()


def decide_option_b_outcome(
    *,
    g0_ok: bool,
    g1a_ok: bool,
    g1b_ok: bool,
    g3_llama_ok: bool,
    g3_flm_ok: bool,
    g4_ok: bool,
    g5_llama_ok: bool,
    g5_flm_ok: bool,
    g6b_flm_rebuild_ok: bool,
    g7_option2_open: bool,
) -> dict:
    """Evaluate the Option B -> Option A / Option C / Phase 4 state machine (plan.md §5 & §7.2)."""
    if not g0_ok:
        return {
            "winner": "blocked",
            "phase4_option2_action": "closed",
            "option_c_exit_ramp_triggered": False,
            "demoted_from_option_b_to_a": False,
            "flm_role": "blocked",
            "phase4_engineering_days": 0,
            "rationale": (
                "Gate G0 failed: Phase 0 physical, kernel GTT (>= 18 GiB), disk, slice, or "
                "FLM zero-egress prerequisites are unmet. Block downloads and Phase 1."
            ),
        }

    if not g4_ok:
        return {
            "winner": "blocked",
            "phase4_option2_action": "closed",
            "option_c_exit_ramp_triggered": False,
            "demoted_from_option_b_to_a": False,
            "flm_role": "blocked",
            "phase4_engineering_days": 0,
            "rationale": (
                "Gate G4 failed: GUI action-safety policy or >= 20-screen prompt-injection "
                "red-team failed. Block autonomous desktop clicks and Phase 2 pilot."
            ),
        }

    # Lane 2 (FLM) succeeds only if G1B, G3 parity, G5 pilot, AND G6B MIT source rebuild all pass.
    if g1b_ok and g3_flm_ok and g5_flm_ok and g6b_flm_rebuild_ok:
        return {
            "winner": "flm",
            "phase4_option2_action": "closed",
            "option_c_exit_ramp_triggered": False,
            "demoted_from_option_b_to_a": False,
            "flm_role": "permanent_production_brain",
            "phase4_engineering_days": 0,
            "rationale": (
                "Option B succeeded on Lane 2 (FLM): passed G1B, G3 parity, G5 5-task pilot, "
                "and Gate G6B local MIT flm-dev-kit rebuild + B2 zero-egress. Promote FLM to "
                "permanent production brain and skip Phase 4 (Option 2)."
            ),
        }

    # Otherwise FLM is disqualified or demoted (Option B -> Option A).
    if not g1b_ok:
        flm_demotion_reason = (
            "Lane 2 (FLM) failed G1B (SDK date-gap / not installable or #709 MAP_LOCKED "
            "err=-12 RAM fit); demoted Option B -> Option A."
        )
    elif not g3_flm_ok:
        flm_demotion_reason = (
            "Lane 2 (FLM) failed G3 parity (50-screenshot click agreement or toolcall); "
            "demoted Option B -> Option A."
        )
    elif not g5_flm_ok:
        flm_demotion_reason = (
            "Lane 2 (FLM) failed G5 5-task desktop pilot latency/thermal/completion gate; "
            "demoted Option B -> Option A."
        )
    else:
        flm_demotion_reason = (
            "Lane 2 (FLM) passed G5 pilot but failed Gate G6B local MIT flm-dev-kit source "
            "rebuild/parity; demoted FLM to benchmark/aux only (Option B -> Option A)."
        )

    # Evaluate Lane 1 (llama.cpp) under Option A / Option C exit ramp.
    if g1a_ok and g3_llama_ok and g5_llama_ok:
        return {
            "winner": "llama_cpp",
            "phase4_option2_action": "closed",
            "option_c_exit_ramp_triggered": True,
            "demoted_from_option_b_to_a": True,
            "flm_role": "demoted_benchmark_aux_only",
            "phase4_engineering_days": 0,
            "rationale": (
                f"{flm_demotion_reason} Lane 1 (llama.cpp) passed G1A, G3 parity, and G5 "
                "desktop pilot; Option C exit ramp closes Phase 4 (Option 2) at 0 engineering days."
            ),
        }

    if g1a_ok and g3_llama_ok and not g5_llama_ok:
        if g7_option2_open:
            return {
                "winner": "phase4_option2",
                "phase4_option2_action": "open",
                "option_c_exit_ramp_triggered": False,
                "demoted_from_option_b_to_a": True,
                "flm_role": "demoted_benchmark_aux_only",
                "phase4_engineering_days": 21,
                "rationale": (
                    f"{flm_demotion_reason} Best stock GPU llama.cpp passed G1A/G3 accuracy "
                    "but failed G5 latency/thermals, and unified trigger G7 fired; open Phase 4 "
                    "reuse-only Option 2 (npu_vit/ with MIT flm-dev-kit vision xclbins)."
                ),
            }
        return {
            "winner": "playbook_f1_f2",
            "phase4_option2_action": "closed",
            "option_c_exit_ramp_triggered": False,
            "demoted_from_option_b_to_a": True,
            "flm_role": "demoted_benchmark_aux_only",
            "phase4_engineering_days": 0,
            "rationale": (
                f"{flm_demotion_reason} Best stock GPU llama.cpp passed G1A/G3 accuracy but "
                "failed G5, and unified trigger G7 did NOT fire; close Phase 4 (Option 2) "
                "permanently and apply Playbook F1 (720p + ROI crop) or Playbook F2 (smaller VLM)."
            ),
        }

    # Lane 1 failed G1A (mmproj blocked) or G3 (quant parity failed) -> G7 precondition unmet.
    return {
        "winner": "blocked",
        "phase4_option2_action": "closed",
        "option_c_exit_ramp_triggered": False,
        "demoted_from_option_b_to_a": True,
        "flm_role": "demoted_benchmark_aux_only",
        "phase4_engineering_days": 0,
        "rationale": (
            f"{flm_demotion_reason} Lane 1 (llama.cpp) also failed G1A vision or G3 parity, "
            "so Gate G7 accuracy precondition is unmet and Phase 4 (Option 2) remains closed; "
            "escalate quant (UD-IQ4_XS / UD-Q4_K_XL) or apply Playbook F2."
        ),
    }


def check_option3_reentry(
    *,
    upstream_ggml_xdna_merged: bool,
    zero_duplicate_weight_bytes: bool,
    prefill_speedup_x: float,
    g3_parity_ok: bool,
    soak_hours: float,
    gpu_resets: int,
    npu_tdrs: int,
) -> dict:
    """Enforce plan.md §7.1 formal Option 3 closure and external re-entry criteria."""
    blocking_reasons: list[str] = []

    c1_ok = upstream_ggml_xdna_merged is True
    if not c1_ok:
        blocking_reasons.append(
            "Criterion 1 failed: upstream-merged mainline ggml-xdna backend on Linux amdxdna is required"
        )

    c2_ok = zero_duplicate_weight_bytes is True
    if not c2_ok:
        blocking_reasons.append(
            "Criterion 2 failed: zero duplicated LLM weight bytes in RAM (in-place 4-bit GGUF) is required"
        )

    if (
        isinstance(prefill_speedup_x, bool)
        or not isinstance(prefill_speedup_x, (int, float))
        or not math.isfinite(float(prefill_speedup_x))
    ):
        c3_ok = False
        blocking_reasons.append(
            f"Criterion 3 failed: prefill_speedup_x must be a finite number >= 2.0 (got {prefill_speedup_x!r})"
        )
    else:
        speedup = float(prefill_speedup_x)
        c3_ok = speedup >= 2.0
        if not c3_ok:
            blocking_reasons.append(
                f"Criterion 3 failed: prefill_speedup_x={speedup:.2f}x < 2.00x over best stock GPU"
            )

    c4_parity_ok = g3_parity_ok is True
    if not c4_parity_ok:
        blocking_reasons.append(
            "Criterion 4a failed: layer-wise + 50-screenshot Gate G3 parity must pass"
        )

    if (
        isinstance(soak_hours, bool)
        or not isinstance(soak_hours, (int, float))
        or not math.isfinite(float(soak_hours))
    ):
        soak_ok = False
        blocking_reasons.append(
            f"Criterion 4b failed: soak_hours must be a finite number >= 72.0 (got {soak_hours!r})"
        )
    else:
        soak = float(soak_hours)
        soak_ok = soak >= 72.0
        if not soak_ok:
            blocking_reasons.append(
                f"Criterion 4b failed: soak_hours={soak:.1f}h < 72.0h minimum soak"
            )

    if isinstance(gpu_resets, bool) or not isinstance(gpu_resets, int) or gpu_resets != 0:
        resets_ok = False
        blocking_reasons.append(
            f"Criterion 4c failed: gpu_resets must be 0 (got {gpu_resets!r})"
        )
    else:
        resets_ok = True

    if isinstance(npu_tdrs, bool) or not isinstance(npu_tdrs, int) or npu_tdrs != 0:
        tdrs_ok = False
        blocking_reasons.append(
            f"Criterion 4d failed: npu_tdrs must be 0 (got {npu_tdrs!r})"
        )
    else:
        tdrs_ok = True

    reentry_allowed = len(blocking_reasons) == 0
    return {
        "option3_status": "reentry_eligible" if reentry_allowed else "formally_closed",
        "reentry_allowed": reentry_allowed,
        "blocking_reasons": blocking_reasons,
        "criteria_met": {
            "upstream_ggml_xdna_merged": c1_ok,
            "zero_duplicate_weight_bytes": c2_ok,
            "prefill_speedup_2x": c3_ok,
            "g3_parity_ok": c4_parity_ok,
            "soak_72h_zero_resets_tdrs": soak_ok and resets_ok and tdrs_ok,
        },
        "engineering_days_allocated": 0,
    }


def _parse_artifact_spec(spec: str) -> tuple[str, float]:
    name, sep, size_raw = spec.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError(f"Artifact must be NAME=GIB (got {spec!r})")
    try:
        size = float(size_raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid GiB size in {spec!r}: {exc}") from exc
    return name.strip(), size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sequential disk planner, Option B state machine, and Option 3 governance."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_disk = sub.add_parser("disk-plan", help="Plan Rule S vs Rule C disk lifecycle.")
    p_disk.add_argument("--free-gib", type=float, required=True, help="Free disk space in GiB.")
    p_disk.add_argument("--safety-floor-gib", type=float, default=10.0)
    p_disk.add_argument(
        "--artifact",
        action="append",
        type=_parse_artifact_spec,
        default=None,
        help="Optional NAME=GIB pair (repeatable; defaults to plan.md Phase 1 set).",
    )

    p_opt3 = sub.add_parser("option3-reentry", help="Check plan.md §7.1 Option 3 re-entry criteria.")
    p_opt3.add_argument("--upstream-merged", action="store_true")
    p_opt3.add_argument("--zero-duplicate-weights", action="store_true")
    p_opt3.add_argument("--prefill-speedup-x", type=float, default=0.0)
    p_opt3.add_argument("--g3-parity-ok", action="store_true")
    p_opt3.add_argument("--soak-hours", type=float, default=0.0)
    p_opt3.add_argument("--gpu-resets", type=int, default=0)
    p_opt3.add_argument("--npu-tdrs", type=int, default=0)

    args = parser.parse_args(argv)

    if args.cmd == "disk-plan":
        artifacts = args.artifact if args.artifact is not None else DEFAULT_PHASE1_ARTIFACTS
        result = plan_sequential_downloads(
            args.free_gib,
            artifacts,
            safety_floor_gib=args.safety_floor_gib,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["rule_s_feasible"] else 1

    if args.cmd == "option3-reentry":
        result = check_option3_reentry(
            upstream_ggml_xdna_merged=args.upstream_merged,
            zero_duplicate_weight_bytes=args.zero_duplicate_weights,
            prefill_speedup_x=args.prefill_speedup_x,
            g3_parity_ok=args.g3_parity_ok,
            soak_hours=args.soak_hours,
            gpu_resets=args.gpu_resets,
            npu_tdrs=args.npu_tdrs,
        )
        print(json.dumps(result, indent=2))
        return 0 if result["reentry_allowed"] else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
