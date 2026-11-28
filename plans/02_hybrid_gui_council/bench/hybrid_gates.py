"""Pure decision gates and engine-selection logic for Phase 1 hybrid benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class GateVerdict:
    """Result of evaluating one go/no-go decision gate."""

    gate: str
    passed: bool
    summary: str
    recommendation: str = ""


def _num(summary: Mapping[str, Any], key: str, default: float) -> float:
    value = summary.get(key, default)
    return float(default if value is None else value)


def evaluate_g1a(summary: Mapping[str, Any]) -> GateVerdict:
    """Evaluate Gate G1A (baseline viability, memory fit, zero TDRs, verified backend)."""
    step = _num(summary, "total_step_s", float("inf"))
    pss = _num(summary, "peak_pss_gib", float("inf"))
    faults = _num(
        summary,
        "max_major_faults_per_s",
        _num(summary, "major_faults_per_s", float("inf")),
    )
    swap = _num(summary, "peak_swap_mib", float("inf"))
    tdrs = int(summary.get("total_tdrs", -1))
    verified = summary.get("all_backends_verified") is True

    failures: list[str] = []
    if step > 4.5:
        failures.append(f"total_step_s={step:.2f} > 4.50")
    if pss > 17.5:
        failures.append(f"peak_pss_gib={pss:.2f} > 17.50")
    if faults > 5.0:
        failures.append(f"major_faults_per_s={faults:.2f} > 5.00")
    if swap > 512.0:
        failures.append(f"peak_swap_mib={swap:.1f} > 512.0")
    if tdrs != 0:
        failures.append(f"total_tdrs={tdrs} != 0")
    if not verified:
        failures.append("all_backends_verified != True")

    passed = not failures
    detail = "G1A thresholds met" if passed else f"G1A failed: {', '.join(failures)}"
    return GateVerdict(
        gate="G1A",
        passed=passed,
        summary=detail,
        recommendation="GO" if passed else "NO-GO",
    )


def evaluate_g1b(
    flm_summary: Mapping[str, Any],
    gpu_summary: Mapping[str, Any] | None = None,
    *,
    egress_zero: bool,
    synthetic_only: bool,
    mem_available_gib: float | None = None,
) -> GateVerdict:
    """Evaluate Gate G1B (FLM NPU adoption gate with privacy & GPU comparison)."""
    base = evaluate_g1a(flm_summary)
    flm_step = _num(flm_summary, "total_step_s", float("inf"))
    reasons: list[str] = []
    notes: list[str] = []

    if not base.passed:
        reasons.append(base.summary)
    if not egress_zero:
        reasons.append("egress_zero is False")
    if not synthetic_only:
        reasons.append("synthetic_only is False")
    if mem_available_gib is not None and mem_available_gib < 2.0:
        reasons.append(f"MemAvailable={mem_available_gib:.2f} GiB < 2.00 GiB")

    if flm_step <= 3.0:
        notes.append("stretch target <= 3.0s met")
    elif flm_step <= 4.5:
        notes.append("meets 4.5s target (above 3.0s stretch)")

    if gpu_summary is not None:
        gpu_step = _num(gpu_summary, "total_step_s", float("inf"))
        gpu_healthy = (
            gpu_summary.get("total_tdrs", 0) == 0
            and gpu_summary.get("all_backends_verified", True) is True
            and gpu_step < float("inf")
        )
        if gpu_healthy and flm_step > gpu_step:
            reasons.append(
                f"FLM slower than healthy GPU ({flm_step:.2f}s > {gpu_step:.2f}s)"
            )
        elif gpu_healthy and gpu_step > 0 and flm_step < float("inf"):
            speedup = gpu_step / flm_step if flm_step > 0 else float("inf")
            notes.append(f"vs GPU {gpu_step:.2f}s ({speedup:.2f}x)")
        elif not gpu_healthy:
            notes.append("GPU baseline unhealthy or unavailable")

    passed = not reasons
    if passed:
        summary_text = "FLM adoption gate met"
        if notes:
            summary_text = f"{summary_text} ({'; '.join(notes)})"
    else:
        summary_text = f"FLM adoption gate not met: {'; '.join(reasons)}"

    return GateVerdict(
        gate="G1B",
        passed=passed,
        summary=summary_text,
        recommendation="ADOPT FLM" if passed else "KEEP GPU",
    )


def evaluate_g2_rocm(
    vulkan_summary: Mapping[str, Any],
    rocm_summary: Mapping[str, Any],
) -> GateVerdict:
    """Evaluate Gate G2 (ROCm >= 15% faster than Vulkan with 0 TDRs & verified backend)."""
    v_step = _num(vulkan_summary, "total_step_s", 0.0)
    r_step = _num(rocm_summary, "total_step_s", float("inf"))
    r_tdrs = int(rocm_summary.get("total_tdrs", -1))
    r_verified = rocm_summary.get("all_backends_verified", True) is True

    gain = ((v_step - r_step) / v_step) if v_step > 0 and r_step > 0 else -1.0
    passed = (
        v_step > 0
        and r_step > 0
        and gain >= (0.15 - 1e-12)
        and r_tdrs == 0
        and r_verified
    )

    notes: list[str] = []
    if v_step > 0 and r_step > 0 and r_step < float("inf"):
        notes.append(f"step gain={gain * 100:.1f}% ({v_step:.2f}s -> {r_step:.2f}s)")
    else:
        notes.append("missing positive step timings")
    notes.append(f"tdrs={r_tdrs}")
    if not r_verified:
        notes.append("backend unverified")

    return GateVerdict(
        gate="G2",
        passed=passed,
        summary=f"ROCm comparison: {', '.join(notes)}",
        recommendation="KEEP ROCm" if passed else "KEEP Vulkan",
    )


def evaluate_g5_pilot(
    tasks_passed: int,
    total_tasks: int,
    median_step_s: float,
    p95_step_s: float,
    *,
    decode_tok_s: float | None = None,
    peak_temp_c: float | None = None,
    total_tdrs: int = 0,
    browser_ooms: int = 0,
    max_major_faults_per_s: float | None = None,
) -> GateVerdict:
    """Evaluate Gate G5 (5-task acceptance criteria on completion, latency, and health)."""
    failures: list[str] = []
    if total_tasks <= 0:
        failures.append("total_tasks <= 0")
    else:
        rate = tasks_passed / total_tasks
        if rate < 0.8:
            failures.append(f"pass_rate={rate:.2f} < 0.80")
    if median_step_s > 4.5:
        failures.append(f"median_step_s={median_step_s:.2f} > 4.50")
    if p95_step_s > 6.5:
        failures.append(f"p95_step_s={p95_step_s:.2f} > 6.50")
    if decode_tok_s is not None and decode_tok_s < 10.0:
        failures.append(f"decode_tok_s={decode_tok_s:.2f} < 10.00")
    if peak_temp_c is not None and peak_temp_c > 88.0:
        failures.append(f"peak_temp_c={peak_temp_c:.1f} > 88.0")
    if total_tdrs != 0:
        failures.append(f"total_tdrs={total_tdrs} != 0")
    if browser_ooms != 0:
        failures.append(f"browser_ooms={browser_ooms} != 0")
    if max_major_faults_per_s is not None and max_major_faults_per_s >= 1.0:
        failures.append(f"major_faults_per_s={max_major_faults_per_s:.2f} >= 1.00")

    passed = not failures
    summary_text = (
        f"Pilot acceptance met ({tasks_passed}/{total_tasks}, "
        f"p50={median_step_s:.2f}s, p95={p95_step_s:.2f}s)"
        if passed
        else f"Pilot acceptance failed: {', '.join(failures)}"
    )
    return GateVerdict(
        gate="G5",
        passed=passed,
        summary=summary_text,
        recommendation="PASS" if passed else "FAIL",
    )


def evaluate_g7_option2_trigger(
    *,
    flm_adopted: bool,
    gpu_g5_passed: bool,
    vit_share_pct: float,
    vit_ms: float,
    energy_reduction_pct: float,
    predicted_amdahl_saving_s: float,
) -> GateVerdict:
    """Evaluate Gate G7 (strict 4-conjunctive trigger for Option 2 ViT-only NPU offload)."""
    cond_flm_not_adopted = not flm_adopted
    cond_gpu_failed = not gpu_g5_passed
    cond_latency_dom = vit_share_pct >= 45.0 and vit_ms >= 3000.0
    cond_energy_dom = (
        vit_share_pct >= 40.0
        and vit_ms >= 1500.0
        and energy_reduction_pct >= 40.0
    )
    cond_vit_signal = cond_latency_dom or cond_energy_dom
    cond_amdahl = predicted_amdahl_saving_s >= 1.5

    passed = (
        cond_flm_not_adopted
        and cond_gpu_failed
        and cond_vit_signal
        and cond_amdahl
    )

    unmet: list[str] = []
    if not cond_flm_not_adopted:
        unmet.append("FLM already adopted")
    if not cond_gpu_failed:
        unmet.append("GPU passed G5")
    if not cond_vit_signal:
        unmet.append("ViT dominance/energy signal not met")
    if not cond_amdahl:
        unmet.append(f"Amdahl saving {predicted_amdahl_saving_s:.2f}s < 1.50s")

    summary_text = (
        "Option 2 ViT offload trigger satisfied"
        if passed
        else f"Option 2 remains closed: {'; '.join(unmet)}"
    )
    return GateVerdict(
        gate="G7",
        passed=passed,
        summary=summary_text,
        recommendation="OPEN" if passed else "CLOSED",
    )


def _playbook_recommendation(summary: Mapping[str, Any]) -> str:
    step = _num(summary, "total_step_s", float("inf"))
    pss = _num(summary, "peak_pss_gib", 0.0)
    swap = _num(summary, "peak_swap_mib", 0.0)
    maj_faults = _num(
        summary,
        "max_major_faults_per_s",
        _num(summary, "major_faults_per_s", 0.0),
    )
    vit_share = _num(summary, "vit_share_pct", 0.0)
    vit_ttft_share = _num(summary, "vit_share_of_ttft_pct", 0.0)
    vit_ms = _num(summary, "vit_ms", 0.0)
    decode_raw = summary.get("decode_tok_s")
    decode = float(decode_raw) if decode_raw is not None else None

    if pss > 17.5 or swap > 512.0 or maj_faults > 5.0:
        return "Playbook F3: offload MoE experts (-ot exps=CPU) for RAM/swap pressure"
    if step > 4.5 and (
        vit_share >= 40.0 or vit_ttft_share >= 45.0 or vit_ms >= 1500.0
    ):
        return "Playbook F1: switch to 720p + ROI crop (ViT dominates step latency)"
    if (decode is not None and 0.0 < decode < 10.0) or step > 4.5:
        return "Playbook F2: switch to UD-IQ3_XXS quant (decode/VRAM-bandwidth dominates)"
    return "Proceed to Phase 2"


def select_winning_engine(
    vulkan: Mapping[str, Any],
    flm: Mapping[str, Any] | None = None,
    rocm: Mapping[str, Any] | None = None,
    *,
    flm_egress_zero: bool = False,
    flm_parity_ok: bool = False,
) -> dict[str, Any]:
    """Select the fastest valid runtime engine and attach fallback Playbook guidance."""
    vulkan_valid = (
        vulkan.get("total_tdrs", 0) == 0
        and vulkan.get("all_backends_verified", True) is True
    )
    candidates: list[tuple[str, Mapping[str, Any]]] = []
    if vulkan_valid:
        candidates.append(("Vulkan", vulkan))

    if (
        flm is not None
        and flm_egress_zero
        and flm_parity_ok
        and flm.get("total_tdrs", 0) == 0
        and flm.get("all_backends_verified", True) is True
    ):
        candidates.append(("FLM", flm))

    if (
        rocm is not None
        and rocm.get("total_tdrs", 0) == 0
        and rocm.get("all_backends_verified", True) is True
        and (not vulkan_valid or evaluate_g2_rocm(vulkan, rocm).passed)
    ):
        candidates.append(("ROCm", rocm))

    if not candidates:
        name, selected = ("Vulkan", vulkan)
        rec = "No verified TDR-free engine; diagnose backend fallback or kernel TDRs"
    else:
        name, selected = min(
            candidates,
            key=lambda item: _num(item[1], "total_step_s", float("inf")),
        )
        rec = _playbook_recommendation(selected)

    return {
        "engine": name.lower(),
        "summary": dict(selected),
        "recommendation": rec,
    }


def render_hybrid_gate_report(verdicts: Sequence[GateVerdict]) -> str:
    """Render a sequence of ``GateVerdict`` objects as a Markdown summary table."""
    lines = [
        "| Gate | Result | Summary | Recommendation |",
        "|---|---|---|---|",
    ]
    for verdict in verdicts:
        result = "PASS" if verdict.passed else "FAIL"
        lines.append(
            f"| {verdict.gate} | {result} | {verdict.summary} | {verdict.recommendation} |"
        )
    return "\n".join(lines)
