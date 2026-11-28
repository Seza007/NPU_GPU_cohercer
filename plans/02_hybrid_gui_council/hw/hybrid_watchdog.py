#!/usr/bin/env python3
"""Phase 5 operational session watchdog and Playbook F1/F2/F3 advisor.

Pure, injectable telemetry helpers (Python 3.14 stdlib only) aligned with
plan.md §2 (Gate G5), §4 (Phase 5), §8 (Risk Register), hw/thermal_watch.py,
and common/hybrid_config.toml.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

# Regexes for journalctl -k / dmesg kernel fault parsing.
_MAP_LOCKED_RE = re.compile(
    r"(?:"
    r"\b(?:err|errno|ret|rc|status)\s*=\s*-12\b"
    r"|\berrno\s*=\s*12\b"
    r"|\bmap_locked\b"
    r"|\bmlock\b.*\b(?:fail\w*|enomem|oom)\b"
    r"|\bpin\b.*\bpages?\b.*\b(?:fail\w*|-12|enomem)\b"
    r")",
    re.IGNORECASE,
)

_AMDGPU_TAG_RE = re.compile(r"\bamdgpu\b|drm:amdgpu", re.IGNORECASE)
_AMDGPU_FAULT_RE = re.compile(
    r"(?:"
    r"\bring\b.*\btime(?:d\s*out|out)\b"
    r"|amdgpu_job_timedout"
    r"|\b(?:gpu|asic|soft|mode[12])\s+reset\b"
    r"|\breset\s+(?:begin|started|succeeded|failed)\b"
    r"|\bpage\s*fault\b"
    r"|\bpagefault\b"
    r"|\bvm\s*fault\b"
    r"|vm_l2_protection_fault"
    r")",
    re.IGNORECASE,
)

_AMDXDNA_TAG_RE = re.compile(r"\bamdxdna\b|drm:amdxdna", re.IGNORECASE)
_AMDXDNA_FAULT_RE = re.compile(
    r"(?:"
    r"\btdr\b"
    r"|\bhang\b"
    r"|\bhung\b"
    r"|\btime(?:d\s*out|out)\b"
    r"|\blockup\b"
    r"|\breset\b"
    r"|\*error\*"
    r")",
    re.IGNORECASE,
)
_BENIGN_NEGATION_RE = re.compile(
    r"(?:\b(?:no|without)\s+(?:errors?|faults?|timeouts?|hangs?|resets?)\b"
    r"|(?<![._\d])\b0\s+(?:errors?|faults?)\b)",
    re.IGNORECASE,
)

_MEMAVAILABLE_RE = re.compile(
    r"^MemAvailable:\s*(\d+)\s*(?:kB|KiB)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)

_KIB_PER_GIB = 1024.0 * 1024.0


@dataclass(frozen=True)
class UpstreamWatchItem:
    """Passive upstream PR/issue tracked without local code changes until merged."""

    ref: str
    title: str
    status: str
    trigger_condition: str


UPSTREAM_WATCHLIST: tuple[UpstreamWatchItem, ...] = (
    UpstreamWatchItem(
        ref="ggml-org/llama.cpp#32740",
        title="GPU/Vulkan fused indexed-bias FlashAttention",
        status="watching",
        trigger_condition=(
            "Merged into mainline llama.cpp and verified to eliminate the "
            "0.75 GiB unfused bias buffer and -ub 128/256 restriction on gfx1152."
        ),
    ),
    UpstreamWatchItem(
        ref="ggml-org/llama.cpp#32218",
        title="DSpark MTP speculative drafter for Inkling 2 Mini",
        status="watching",
        trigger_condition=(
            "Merged into mainline llama.cpp and verified to deliver an "
            "end-to-end decode speedup on Krackan Point at 25 W."
        ),
    ),
    UpstreamWatchItem(
        ref="ggml-org/llama.cpp#21725",
        title="Upstream zero-copy 4-bit GGUF ggml-xdna NPU backend",
        status="watching",
        trigger_condition=(
            "Merged mainline on Linux amdxdna with zero duplicated RAM weight "
            "bytes, >= 2.0x prefill speedup over best GPU at 25 W, G3 parity "
            "pass, and >= 72h soak with 0 resets/TDRs."
        ),
    ),
)


@dataclass(frozen=True)
class SessionHealthSnapshot:
    """Point-in-time operational telemetry for a hybrid inference session."""

    temp_c: float
    mem_available_gib: float
    major_faults_per_s: float
    swap_mib: float
    amdgpu_resets: int = 0
    amdxdna_tdrs: int = 0
    map_locked_ooms: int = 0


def parse_kernel_faults(journal_text: str) -> dict[str, Any]:
    """Parse ``journalctl -k`` text for GPU resets, NPU TDRs, and #709 err=-12 faults.

    Returns:
        ``{"amdgpu_resets": int, "amdxdna_tdrs": int, "map_locked_ooms": int,
        "total_faults": int, "lines": list[str]}``.
    """
    amdgpu_resets = 0
    amdxdna_tdrs = 0
    map_locked_ooms = 0
    lines: list[str] = []

    for raw_line in journal_text.splitlines():
        line = raw_line.strip()
        if not line or _BENIGN_NEGATION_RE.search(line):
            continue

        if _MAP_LOCKED_RE.search(line):
            map_locked_ooms += 1
            lines.append(line)
        elif _AMDGPU_TAG_RE.search(line) and _AMDGPU_FAULT_RE.search(line):
            amdgpu_resets += 1
            lines.append(line)
        elif _AMDXDNA_TAG_RE.search(line) and _AMDXDNA_FAULT_RE.search(line):
            amdxdna_tdrs += 1
            lines.append(line)

    total_faults = amdgpu_resets + amdxdna_tdrs + map_locked_ooms
    return {
        "amdgpu_resets": amdgpu_resets,
        "amdxdna_tdrs": amdxdna_tdrs,
        "map_locked_ooms": map_locked_ooms,
        "total_faults": total_faults,
        "lines": lines,
    }


def parse_meminfo_available_gib(meminfo_text: str) -> float:
    """Parse ``MemAvailable:`` (KiB) from ``/proc/meminfo`` text into binary GiB."""
    match = _MEMAVAILABLE_RE.search(meminfo_text)
    if match is None:
        raise ValueError("MemAvailable entry not found in /proc/meminfo text")
    kib = int(match.group(1))
    return kib / _KIB_PER_GIB


class HybridSessionWatchdog:
    """Evaluates live or replayed session snapshots against Gate G5 health bounds."""

    def __init__(
        self,
        warn_temp_c: float = 88.0,
        abort_temp_c: float = 95.0,
        min_mem_available_gib: float = 2.0,
        max_major_faults_per_s: float = 1.0,
        max_swap_mib: float = 512.0,
        critical_mem_available_gib: float = 1.0,
    ) -> None:
        self.warn_temp_c = float(warn_temp_c)
        self.abort_temp_c = float(abort_temp_c)
        self.min_mem_available_gib = float(min_mem_available_gib)
        self.max_major_faults_per_s = float(max_major_faults_per_s)
        self.max_swap_mib = float(max_swap_mib)
        self.critical_mem_available_gib = float(critical_mem_available_gib)

    def evaluate(self, snapshot: SessionHealthSnapshot) -> dict[str, Any]:
        """Classify snapshot as ``OK``, ``WARN``, or ``ABORT`` with reasons."""
        reasons: list[str] = []
        should_abort = False
        has_warn = False

        if snapshot.temp_c >= self.abort_temp_c:
            should_abort = True
            reasons.append(
                f"thermal abort: temp_c={snapshot.temp_c:.1f} >= {self.abort_temp_c:.1f}"
            )
        elif snapshot.temp_c >= self.warn_temp_c:
            has_warn = True
            reasons.append(
                f"thermal warning: temp_c={snapshot.temp_c:.1f} >= {self.warn_temp_c:.1f}"
            )

        if snapshot.amdgpu_resets > 0:
            should_abort = True
            reasons.append(f"amdgpu resets detected: {snapshot.amdgpu_resets}")

        if snapshot.amdxdna_tdrs > 0:
            should_abort = True
            reasons.append(f"amdxdna TDRs detected: {snapshot.amdxdna_tdrs}")

        if snapshot.map_locked_ooms > 0:
            should_abort = True
            reasons.append(
                f"MAP_LOCKED / #709 err=-12 failures detected: {snapshot.map_locked_ooms}"
            )

        if snapshot.mem_available_gib < self.critical_mem_available_gib:
            should_abort = True
            reasons.append(
                f"critical memory pressure: mem_available_gib={snapshot.mem_available_gib:.2f} "
                f"< {self.critical_mem_available_gib:.2f}"
            )
        elif snapshot.mem_available_gib < self.min_mem_available_gib:
            has_warn = True
            reasons.append(
                f"low MemAvailable: mem_available_gib={snapshot.mem_available_gib:.2f} "
                f"< {self.min_mem_available_gib:.2f}"
            )

        if snapshot.major_faults_per_s >= self.max_major_faults_per_s:
            has_warn = True
            reasons.append(
                f"page thrashing: major_faults_per_s={snapshot.major_faults_per_s:.2f} "
                f">= {self.max_major_faults_per_s:.2f}"
            )

        if snapshot.swap_mib > self.max_swap_mib:
            has_warn = True
            reasons.append(
                f"swap pressure: swap_mib={snapshot.swap_mib:.1f} > {self.max_swap_mib:.1f}"
            )

        if should_abort:
            status = "ABORT"
        elif has_warn:
            status = "WARN"
        else:
            status = "OK"

        return {
            "status": status,
            "reasons": reasons,
            "should_abort": should_abort,
        }


def recommend_fallback_playbook(
    *,
    p50_step_s: float,
    p95_step_s: float,
    vit_share_pct: float,
    decode_tok_s: float,
    peak_pss_gib: float,
    mem_available_gib: float,
    temp_peak_c: float,
    total_faults: int,
    slice_max_gib: float = 17.5,
) -> dict[str, Any]:
    """Recommend Phase 5 operational action or Playbook F1/F2/F3 fallback."""
    if total_faults > 0 or temp_peak_c >= 95.0:
        triggers: list[str] = []
        if total_faults > 0:
            triggers.append(f"total_faults={total_faults}")
        if temp_peak_c >= 95.0:
            triggers.append(f"temp_peak_c={temp_peak_c:.1f} >= 95.0")
        return {
            "playbook": "ABORT_THERMAL_OR_TDR",
            "reason": f"Kernel fault or thermal ceiling breached ({', '.join(triggers)})",
            "action": (
                "Abort session immediately, cool down below 70C, and inspect "
                "journalctl -k before resuming."
            ),
        }

    if peak_pss_gib > slice_max_gib or mem_available_gib < 2.0:
        triggers = []
        if peak_pss_gib > slice_max_gib:
            triggers.append(f"peak_pss_gib={peak_pss_gib:.2f} > {slice_max_gib:.2f}")
        if mem_available_gib < 2.0:
            triggers.append(f"mem_available_gib={mem_available_gib:.2f} < 2.00")
        return {
            "playbook": "PLAYBOOK_F3_CPU_MOE_OFFLOAD",
            "reason": f"Memory pressure exceeds slice/desktop budget ({', '.join(triggers)})",
            "action": "Enable CPU MoE expert offload (-ot exps=CPU) with no --mlock.",
        }

    if p50_step_s > 8.0 or p95_step_s > 12.0:
        latency_str = f"p50={p50_step_s:.2f}s, p95={p95_step_s:.2f}s"
        if vit_share_pct >= 40.0:
            return {
                "playbook": "PLAYBOOK_F1_720P_ROI",
                "reason": (
                    f"Step latency exceeded Gate G5 ({latency_str}) and ViT dominates "
                    f"({vit_share_pct:.1f}% >= 40.0%)"
                ),
                "action": (
                    "Switch to two-stage 720p overview (~576 tok) + 480x480 ROI "
                    "(~144 tok) and re-verify parity."
                ),
            }
        if decode_tok_s < 10.0:
            return {
                "playbook": "PLAYBOOK_F2_SMALLER_VLM",
                "reason": (
                    f"Step latency exceeded Gate G5 ({latency_str}) and decode is "
                    f"bandwidth-bound ({decode_tok_s:.2f} tok/s < 10.0)"
                ),
                "action": (
                    "Evaluate smaller VLM/quant fallback (UD-IQ3_XXS or qwen3.5:9b) "
                    "on the 5-task pilot."
                ),
            }
        return {
            "playbook": "PLAYBOOK_F1_720P_ROI",
            "reason": (
                f"Step latency exceeded Gate G5 ({latency_str}) with adequate decode "
                f"({decode_tok_s:.2f} tok/s); apply fastest visual-token reduction"
            ),
            "action": (
                "Switch to two-stage 720p overview (~576 tok) + 480x480 ROI "
                "(~144 tok) and re-verify parity."
            ),
        }

    note = (
        f" (note: temp_peak_c={temp_peak_c:.1f}C >= 88.0C warning)"
        if temp_peak_c >= 88.0
        else ""
    )
    return {
        "playbook": "NONE",
        "reason": f"Within Gate G5 operational envelope{note}",
        "action": "Keep current runtime configuration; continue thermal/audit monitoring.",
    }
