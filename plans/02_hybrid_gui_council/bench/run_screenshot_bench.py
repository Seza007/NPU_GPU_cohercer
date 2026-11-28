"""Synthetic screenshot benchmark runner, sysfs/proc parsers, and CLI.

Runs strictly against synthetic screenshots and OpenAI-compatible local
endpoints (``llama-server`` on ``:8080/v1`` or ``flm serve`` on ``:52625/v1``)
or an offline ``--mock`` mode. Python 3.14 stdlib only.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable
import urllib.request

SUPPORTED_RUNTIMES: tuple[str, ...] = ("llama_vulkan", "llama_rocm", "flm")

DEFAULT_ENDPOINTS: dict[str, str] = {
    "llama_vulkan": "http://127.0.0.1:8080/v1/chat/completions",
    "llama_rocm": "http://127.0.0.1:8080/v1/chat/completions",
    "flm": "http://127.0.0.1:52625/v1/chat/completions",
}

_GIB_BYTES = 1024**3
_KIB_PER_GIB = 1024 * 1024

_CPU_FALLBACK_RE = re.compile(
    r"(?:using\s+cpu\s+backend"
    r"|falling\s+back\s+to\s+cpu"
    r"|fallback\s+to\s+cpu"
    r"|running\s+on\s+cpu"
    r"|\bno\s+(?:vulkan|hip|rocm)\s+devices?\b"
    r"|\b0\s+(?:vulkan|hip|rocm)\s+devices?\b"
    r"|failed\s+to\s+initialize\s+(?:vulkan|rocm|hip)"
    r"|failed\s+to\s+open\s+/dev/accel"
    r"|npu\s+unavailable)",
    re.IGNORECASE,
)

_RUNTIME_PROOF_RE: dict[str, re.Pattern[str]] = {
    "llama_vulkan": re.compile(r"\b(?:ggml_vulkan|vulkan|radv)\b", re.IGNORECASE),
    "llama_rocm": re.compile(r"\b(?:ggml_hip|rocm|hip|gfx1152)\b", re.IGNORECASE),
    "flm": re.compile(r"\b(?:flm|fastflowlm|npu|amdxdna|xdna|aie2p)\b", re.IGNORECASE),
}


@dataclass
class ScreenshotMetric:
    """Telemetry captured for one synthetic screenshot inference step."""

    screenshot_id: str
    runtime: str
    quant: str
    resolution: str
    vit_ms: float = 0.0
    prefill_ms: float = 0.0
    ttft_ms: float = 0.0
    decode_tok_s: float = 0.0
    action_tokens: int = 0
    total_step_s: float = 0.0
    pkg_energy_j: float = 0.0
    pss_gib: float = 0.0
    gtt_gib: float = 0.0
    swap_mib: float = 0.0
    major_faults_per_s: float = 0.0
    temp_peak_c: float = 0.0
    backend_verified: bool = True
    kernel_resets_tdrs: int = 0
    passed: bool = True
    failure_reason: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> bool:
        """Enforce backend-verification and kernel-TDR pass invariants."""
        if self.kernel_resets_tdrs < 0:
            raise ValueError("kernel_resets_tdrs must be >= 0")

        reasons: list[str] = []
        if self.failure_reason:
            reasons.extend(
                part.strip()
                for part in self.failure_reason.split(";")
                if part.strip()
            )

        if not self.backend_verified:
            self.passed = False
            if "backend unverified" not in reasons:
                reasons.append("backend unverified")

        if self.kernel_resets_tdrs > 0:
            self.passed = False
            if "kernel reset or TDR detected" not in reasons:
                reasons.append("kernel reset or TDR detected")

        self.failure_reason = "; ".join(reasons)
        return self.passed


def parse_rapl_energy_uj(text: str) -> float:
    """Parse an integer microjoule RAPL counter string into joules."""
    raw = text.strip()
    if not raw:
        raise ValueError("RAPL energy reading is empty")
    value_uj = int(raw)
    if value_uj < 0:
        raise ValueError(f"RAPL energy counter cannot be negative: {value_uj}")
    return value_uj / 1_000_000.0


def read_rapl_energy_uj(
    path: str | Path = "/sys/class/powercap/intel-rapl:0/energy_uj",
) -> float:
    """Read package energy in joules from sysfs RAPL, returning 0.0 if unreadable."""
    try:
        return parse_rapl_energy_uj(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0


def parse_smaps_rollup_pss_gib(text: str) -> float:
    """Parse ``/proc/<pid>/smaps_rollup`` text and return PSS in binary GiB."""
    for line in text.splitlines():
        if line.startswith("Pss:"):
            parts = line.split()
            if len(parts) < 2:
                break
            kb = int(parts[1])
            if kb < 0:
                raise ValueError(f"PSS cannot be negative: {kb}")
            return kb / _KIB_PER_GIB
    raise ValueError("Pss field missing")


def read_proc_pss_gib(pid: int) -> float:
    """Read process PSS in GiB from ``/proc/<pid>/smaps_rollup``."""
    try:
        return parse_smaps_rollup_pss_gib(
            Path(f"/proc/{pid}/smaps_rollup").read_text(encoding="utf-8")
        )
    except (OSError, ValueError):
        return 0.0


def parse_gtt_used_gib(text: str) -> float:
    """Parse GTT memory usage in GiB from sysfs integer bytes or debugfs ``amdgpu_gem_info``."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("GTT usage text is empty")
    if re.fullmatch(r"[0-9]+", stripped):
        return int(stripped) / _GIB_BYTES

    match = re.search(
        r"\b([0-9]+)\s+bytes\s+in\s+[0-9]+\s+objects[^\n]*GTT",
        text,
        re.IGNORECASE,
    )
    if match is None:
        match = re.search(r"GTT[^\n]*?\b([0-9]+)\s+bytes\b", text, re.IGNORECASE)
    if match is None:
        raise ValueError("GTT usage field missing")
    return int(match.group(1)) / _GIB_BYTES


def read_gtt_used_gib(
    path: str | Path = "/sys/kernel/debug/dri/0/amdgpu_gem_info",
) -> float:
    """Read GTT used memory in GiB from sysfs or debugfs, returning 0.0 on error."""
    try:
        return parse_gtt_used_gib(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.0


def verify_backend_from_stderr(runtime: str, stderr_text: str) -> bool:
    """Return True iff stderr proves the requested runtime backend without CPU fallback."""
    if runtime not in SUPPORTED_RUNTIMES:
        raise ValueError(f"unsupported runtime: {runtime}")
    if not stderr_text or not stderr_text.strip():
        return False
    if _CPU_FALLBACK_RE.search(stderr_text):
        return False
    return _RUNTIME_PROOF_RE[runtime].search(stderr_text) is not None


@runtime_checkable
class VisionClient(Protocol):
    """Protocol for vision-language inference clients used by ``run_benchmark``."""

    def infer(self, screenshot: str, runtime: str, quant: str) -> dict[str, Any]:
        """Run one multimodal inference request and return response/telemetry JSON."""


def _normalize_chat_endpoint(endpoint: str) -> str:
    cleaned = endpoint.strip().rstrip("/")
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return cleaned


class OpenAIHTTPVisionClient:
    """OpenAI-compatible HTTP client supporting ``llama-server`` and ``flm serve``."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:8080/v1/chat/completions",
        opener: Callable[..., Any] = urllib.request.urlopen,
        *,
        timeout: float = 120.0,
    ) -> None:
        self.endpoint = _normalize_chat_endpoint(endpoint)
        self.opener = opener
        self.timeout = timeout

    def infer(self, screenshot: str, runtime: str, quant: str) -> dict[str, Any]:
        """Send one chat-completion request for a synthetic screenshot."""
        payload = {
            "model": quant,
            "messages": [{"role": "user", "content": screenshot}],
            "max_tokens": 60,
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        response = self.opener(req, timeout=self.timeout)
        try:
            raw = response.read()
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                close()
        text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise ValueError("expected JSON object from OpenAI endpoint")
        return parsed


def _pick_field(
    key: str,
    default: Any,
    *sources: Mapping[str, Any],
) -> Any:
    for src in sources:
        if key in src and src[key] is not None:
            return src[key]
    return default


def _build_metric_from_response(
    screenshot_id: str,
    runtime: str,
    quant: str,
    resolution: str,
    resp: Mapping[str, Any],
    elapsed_ms: float,
) -> ScreenshotMetric:
    telemetry = resp.get("telemetry") if isinstance(resp.get("telemetry"), Mapping) else {}
    timings = resp.get("timings") if isinstance(resp.get("timings"), Mapping) else {}
    usage = resp.get("usage") if isinstance(resp.get("usage"), Mapping) else {}

    vit_ms = float(_pick_field("vit_ms", 0.0, resp, telemetry, timings))
    if vit_ms == 0.0 and _pick_field("vit_s", None, resp, telemetry) is not None:
        vit_ms = float(_pick_field("vit_s", 0.0, resp, telemetry)) * 1000.0

    prefill_raw = _pick_field("prefill_ms", None, resp, telemetry)
    if prefill_raw is None:
        prefill_raw = timings.get("prompt_ms")
    prefill_ms = float(prefill_raw) if prefill_raw is not None else elapsed_ms

    ttft_raw = _pick_field("ttft_ms", None, resp, telemetry)
    ttft_ms = float(ttft_raw) if ttft_raw is not None else (vit_ms + prefill_ms)

    action_tokens = int(
        _pick_field(
            "action_tokens",
            timings.get("predicted_n") or usage.get("completion_tokens") or 30,
            resp,
            telemetry,
        )
    )

    decode_raw = _pick_field("decode_tok_s", None, resp, telemetry)
    if decode_raw is None:
        decode_raw = timings.get("predicted_per_second")
    if decode_raw is None and timings.get("predicted_ms"):
        pred_ms = float(timings["predicted_ms"])
        if pred_ms > 0:
            decode_raw = action_tokens / (pred_ms / 1000.0)
    decode_tok_s = float(decode_raw) if decode_raw is not None else 12.0

    total_step_raw = _pick_field("total_step_s", None, resp, telemetry)
    if total_step_raw is not None:
        total_step_s = float(total_step_raw)
    else:
        decode_s = (action_tokens / decode_tok_s) if decode_tok_s > 0 else 0.0
        total_step_s = (ttft_ms / 1000.0) + decode_s

    explicit_verified = _pick_field("backend_verified", None, resp, telemetry)
    if explicit_verified is not None:
        backend_verified = bool(explicit_verified)
    elif isinstance(_pick_field("stderr", None, resp, telemetry), str):
        backend_verified = verify_backend_from_stderr(
            runtime, str(_pick_field("stderr", "", resp, telemetry))
        )
    else:
        backend_verified = True

    return ScreenshotMetric(
        screenshot_id=screenshot_id,
        runtime=runtime,
        quant=quant,
        resolution=str(_pick_field("resolution", resolution, resp, telemetry)),
        vit_ms=vit_ms,
        prefill_ms=prefill_ms,
        ttft_ms=ttft_ms,
        decode_tok_s=decode_tok_s,
        action_tokens=action_tokens,
        total_step_s=total_step_s,
        pkg_energy_j=float(_pick_field("pkg_energy_j", 0.0, resp, telemetry)),
        pss_gib=float(_pick_field("pss_gib", 0.0, resp, telemetry)),
        gtt_gib=float(_pick_field("gtt_gib", 0.0, resp, telemetry)),
        swap_mib=float(_pick_field("swap_mib", 0.0, resp, telemetry)),
        major_faults_per_s=float(
            _pick_field("major_faults_per_s", 0.0, resp, telemetry)
        ),
        temp_peak_c=float(_pick_field("temp_peak_c", 0.0, resp, telemetry)),
        backend_verified=backend_verified,
        kernel_resets_tdrs=int(
            _pick_field("kernel_resets_tdrs", 0, resp, telemetry)
        ),
        passed=bool(_pick_field("passed", True, resp, telemetry)),
        failure_reason=str(_pick_field("failure_reason", "", resp, telemetry)),
    )


def run_benchmark(
    runtime: str = "llama_vulkan",
    quant: str = "UD-Q3_K_XL",
    screenshots: int = 20,
    *,
    mock: bool = False,
    client: VisionClient | None = None,
    resolution: str = "1080p",
) -> list[ScreenshotMetric]:
    """Execute ``screenshots`` synthetic steps and return per-step metrics."""
    if runtime not in SUPPORTED_RUNTIMES:
        raise ValueError(f"unsupported runtime: {runtime}")
    if screenshots < 0:
        raise ValueError("screenshots must be >= 0")

    rows: list[ScreenshotMetric] = []
    for index in range(screenshots):
        screenshot_id = f"synthetic-{index + 1:02d}"
        if mock:
            rows.append(
                ScreenshotMetric(
                    screenshot_id=screenshot_id,
                    runtime=runtime,
                    quant=quant,
                    resolution=resolution,
                    vit_ms=500.0,
                    prefill_ms=1500.0,
                    ttft_ms=2000.0,
                    decode_tok_s=15.0,
                    action_tokens=30,
                    total_step_s=4.0,
                    pkg_energy_j=25.0,
                    pss_gib=14.9,
                    gtt_gib=13.5,
                    swap_mib=0.0,
                    major_faults_per_s=0.0,
                    temp_peak_c=78.0,
                    backend_verified=True,
                    kernel_resets_tdrs=0,
                )
            )
            continue

        if client is None:
            rows.append(
                ScreenshotMetric(
                    screenshot_id=screenshot_id,
                    runtime=runtime,
                    quant=quant,
                    resolution=resolution,
                    backend_verified=False,
                )
            )
            continue

        start = time.monotonic()
        raw_resp = client.infer(f"synthetic screenshot {index + 1}", runtime, quant)
        elapsed_ms = (time.monotonic() - start) * 1000.0
        resp = raw_resp if isinstance(raw_resp, Mapping) else {}
        rows.append(
            _build_metric_from_response(
                screenshot_id,
                runtime,
                quant,
                resolution,
                resp,
                elapsed_ms,
            )
        )
    return rows


def summarize_run(metrics: Sequence[ScreenshotMetric]) -> dict[str, Any]:
    """Aggregate per-screenshot metrics into median/p95/peak summary statistics."""

    def med(key: str) -> float:
        if not metrics:
            return 0.0
        return float(statistics.median(float(getattr(item, key)) for item in metrics))

    def p95(key: str) -> float:
        if not metrics:
            return 0.0
        vals = sorted(float(getattr(item, key)) for item in metrics)
        idx = min(len(vals) - 1, max(0, math.ceil(0.95 * len(vals)) - 1))
        return vals[idx]

    step = med("total_step_s")
    vit = med("vit_ms")
    ttft = med("ttft_ms")
    passed_count = sum(1 for item in metrics if item.passed)

    return {
        "total_step_s": step,
        "total_step_s_p95": p95("total_step_s"),
        "vit_ms": vit,
        "vit_ms_p95": p95("vit_ms"),
        "prefill_ms": med("prefill_ms"),
        "prefill_ms_p95": p95("prefill_ms"),
        "ttft_ms": ttft,
        "ttft_ms_p95": p95("ttft_ms"),
        "vit_share_pct": (100.0 * vit / (step * 1000.0)) if step > 0 else 0.0,
        "vit_share_of_ttft_pct": (100.0 * vit / ttft) if ttft > 0 else 0.0,
        "decode_tok_s": med("decode_tok_s"),
        "median_energy_j": med("pkg_energy_j"),
        "peak_pss_gib": max((item.pss_gib for item in metrics), default=0.0),
        "peak_gtt_gib": max((item.gtt_gib for item in metrics), default=0.0),
        "peak_swap_mib": max((item.swap_mib for item in metrics), default=0.0),
        "max_major_faults_per_s": max(
            (item.major_faults_per_s for item in metrics), default=0.0
        ),
        "peak_temp_c": max((item.temp_peak_c for item in metrics), default=0.0),
        "total_tdrs": sum(item.kernel_resets_tdrs for item in metrics),
        "all_backends_verified": all(item.backend_verified for item in metrics),
        "passed_count": passed_count,
        "total_count": len(metrics),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run synthetic screenshot benchmarks against local inference endpoints.",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Generate synthetic offline metrics without calling an HTTP endpoint.",
    )
    parser.add_argument(
        "--runtime",
        default="llama_vulkan",
        choices=list(SUPPORTED_RUNTIMES),
        help="Target inference runtime.",
    )
    parser.add_argument(
        "--quant",
        default="UD-Q3_K_XL",
        help="Model / quant identifier.",
    )
    parser.add_argument(
        "--screenshots",
        type=int,
        default=20,
        help="Number of synthetic screenshots to evaluate.",
    )
    parser.add_argument(
        "--endpoint",
        default=None,
        help="Override OpenAI chat-completions endpoint URL.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output JSON path for metrics and summary.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running synthetic screenshot benchmarks."""
    args = _build_parser().parse_args(argv)
    client: VisionClient | None = None
    if not args.mock:
        endpoint = args.endpoint or DEFAULT_ENDPOINTS[args.runtime]
        client = OpenAIHTTPVisionClient(endpoint=endpoint)

    rows = run_benchmark(
        runtime=args.runtime,
        quant=args.quant,
        screenshots=args.screenshots,
        mock=args.mock,
        client=client,
    )
    payload = {
        "runtime": args.runtime,
        "quant": args.quant,
        "metrics": [asdict(row) for row in rows],
        "summary": summarize_run(rows),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
