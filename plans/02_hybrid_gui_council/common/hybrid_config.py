"""Loader and pre-flight memory guards for common/hybrid_config.toml (stdlib only)."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tomllib

DEFAULT_HYBRID = Path(__file__).with_name("hybrid_config.toml")
REQUIRED_HYBRID_SECTIONS = ("brain", "flm", "mod", "gui", "parity", "limits", "cloud", "paths")

GiB = 1024 ** 3

# Verified Inkling 2 Mini GGUF weights in binary GiB (ADDENDUM-01A Item 5, VERIFICATION V14/V70).
INKLING_QUANT_GIB: dict[str, float] = {
    "UD-IQ1_S": 7.76e9 / GiB,
    "UD-IQ3_XXS": 11.663310784e9 / GiB,
    "UD-Q3_K_XL": 13.631779296e9 / GiB,
    "UD-IQ4_XS": 15.733756512e9 / GiB,
    "UD-Q4_K_M": 16.61e9 / GiB,
    "UD-Q4_K_XL": 17.629760736e9 / GiB,
    "UD-Q8_K_XL": 22.87e9 / GiB,
    "FLM-NPU2": 16.09,
}

# Inkling 2 Mini 8 effective global KV streams (VERIFICATION V15).
KV_BYTES_PER_TOKEN: dict[str, int] = {
    "f16": 32 * 1024,
    "bf16": 32 * 1024,
    "q8_0": 17 * 1024,
    "q4_0": 9 * 1024,
}


class PreflightMemoryError(ValueError):
    """Raised when a launch configuration violates a hard memory or bias-buffer guard."""


@dataclass(frozen=True)
class MemoryBudgetReport:
    weights_gib: float
    mmproj_gib: float
    kv_gib: float
    bias_gib: float
    runtime_scratch_gib: float
    total_gib: float
    slice_max_gib: float
    ok: bool
    warnings: tuple[str, ...]


def load_hybrid(path: str | os.PathLike | None = None) -> dict:
    """Load and validate common/hybrid_config.toml (or $ADMIN_AGENT_HYBRID_CONFIG)."""
    p = Path(path or os.environ.get("ADMIN_AGENT_HYBRID_CONFIG", DEFAULT_HYBRID)).expanduser()
    try:
        with open(p, "rb") as f:
            cfg = tomllib.load(f)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"Failed to parse TOML configuration at {p}: {exc}") from exc

    missing = [sec for sec in REQUIRED_HYBRID_SECTIONS if sec not in cfg or not isinstance(cfg[sec], dict)]
    if missing:
        raise ValueError(f"Hybrid config at {p} missing required section(s): {', '.join(missing)}")

    for k, v in cfg.get("paths", {}).items():
        if isinstance(v, str):
            cfg["paths"][k] = str(Path(v).expanduser())
    for sec, key in (("brain", "slot_save_path"), ("brain", "llama_server_bin")):
        val = cfg.get(sec, {}).get(key)
        if isinstance(val, str):
            cfg[sec][key] = str(Path(val).expanduser())
    return cfg


def unfused_bias_gib(ctx_size: int, ubatch_size: int, fused_indexed_bias_fa: bool = False) -> float:
    """Exact Inkling 2 Mini unfused relative-position bias tensor size in GiB.

    Formula (VERIFICATION V15, V78 / ADDENDUM-01B Item 14):
        bytes = 192 * ctx_size * ubatch_size
    Examples:
        32768 * 512 * 192 = 3.00 GiB (forbidden on 22.76 GiB RAM)
        32768 * 128 * 192 = 0.75 GiB
        16384 * 256 * 192 = 0.75 GiB
    """
    if ctx_size <= 0 or ubatch_size <= 0:
        raise ValueError("ctx_size and ubatch_size must be positive")
    if fused_indexed_bias_fa:
        return 0.0
    return (192 * ctx_size * ubatch_size) / GiB


def check_bias_buffer_guard(
    ctx_size: int,
    ubatch_size: int,
    *,
    fused_indexed_bias_fa: bool = False,
    max_bias_gib: float = 1.0,
) -> float:
    """Refuse unfused bias configurations exceeding *max_bias_gib* (default 1.0 GiB)."""
    bias = unfused_bias_gib(ctx_size, ubatch_size, fused_indexed_bias_fa=fused_indexed_bias_fa)
    if bias > max_bias_gib:
        raise PreflightMemoryError(
            f"Unfused relative-position bias buffer ({bias:.2f} GiB at ctx={ctx_size}, -ub {ubatch_size}) "
            f"exceeds {max_bias_gib:.2f} GiB guard. Use 16K/-ub 256 or 32K/-ub 128 (0.75 GiB), "
            f"or enable fused GPU indexed-bias FA."
        )
    return bias


def parse_gib(token: str | float | int) -> float:
    """Parse a systemd size token like '17.5G' or numeric GiB to float GiB."""
    if isinstance(token, (int, float)):
        return float(token)
    s = str(token).strip().upper()
    for suffix, mult in (("GIB", 1.0), ("G", 1.0), ("MIB", 1.0 / 1024), ("M", 1.0 / 1024)):
        if s.endswith(suffix):
            return float(s[: -len(suffix)].strip()) * mult
    return float(s)


def estimate_llama_memory_gib(
    weights_gib: float,
    *,
    ctx_size: int = 16384,
    ubatch_size: int = 256,
    kv_type_k: str = "q8_0",
    kv_type_v: str = "q8_0",
    mmproj_gib: float = 0.60,
    fused_indexed_bias_fa: bool = False,
    runtime_scratch_gib: float = 0.50,
    slice_max_gib: float = 17.5,
    cpu_moe_offload: bool = False,
    use_mlock: bool = False,
) -> MemoryBudgetReport:
    """Compute pre-flight RAM budget for mainline llama.cpp Inkling 2 Mini."""
    warnings: list[str] = []
    if use_mlock and cpu_moe_offload:
        raise PreflightMemoryError("--mlock is forbidden with CPU-mmap expert offloading (-ot exps=CPU)")
    if use_mlock:
        warnings.append("--mlock pins weights and risks browser OOM; council plan requires use_mlock=false")

    bias = unfused_bias_gib(ctx_size, ubatch_size, fused_indexed_bias_fa=fused_indexed_bias_fa)
    if bias > 1.0:
        warnings.append(f"Unfused bias buffer is {bias:.2f} GiB (> 1.0 GiB); lower -ub or ctx")

    k_bpt = KV_BYTES_PER_TOKEN.get(kv_type_k.lower(), 32 * 1024)
    v_bpt = KV_BYTES_PER_TOKEN.get(kv_type_v.lower(), 32 * 1024)
    avg_bpt = (k_bpt + v_bpt) / 2.0
    # Add ~0.10 GiB fixed SWA stream overhead (40 SWA streams @ 1024 window).
    kv_gib = (ctx_size * avg_bpt) / GiB + 0.10

    total = weights_gib + mmproj_gib + kv_gib + bias + runtime_scratch_gib
    ok = (bias <= 1.0) and (total <= slice_max_gib or cpu_moe_offload)
    if total > slice_max_gib and not cpu_moe_offload:
        warnings.append(
            f"Estimated RSS {total:.2f} GiB exceeds slice max {slice_max_gib:.2f} GiB without -ot exps=CPU"
        )
    return MemoryBudgetReport(
        weights_gib=round(weights_gib, 3),
        mmproj_gib=round(mmproj_gib, 3),
        kv_gib=round(kv_gib, 3),
        bias_gib=round(bias, 3),
        runtime_scratch_gib=round(runtime_scratch_gib, 3),
        total_gib=round(total, 3),
        slice_max_gib=round(slice_max_gib, 3),
        ok=ok,
        warnings=tuple(warnings),
    )
