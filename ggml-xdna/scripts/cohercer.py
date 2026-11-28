#!/usr/bin/env python3
"""Portable CLI harness for NPU_GPU_cohercer & ggml-xdna.

Subcommands:
  doctor      Inspect kernel, /dev/accel/accel0, xrt-smi, GTT/UMA, binaries, and profiles.
  install     Build libggml-xdna.so, run CTest, and optionally install IRON/profiles.
  ctx-budget  Compute exact GTT/UMA memory budgets and safe context tiers from GGUF metadata.
  serve       Launch unmodified llama-server with Vulkan0 + XDNA0 Mode 2a NPU offload.
  harness     Configure open-source CLI/coding agent harnesses (e.g. OpenCode).
  status      Inspect running server health, memory pressure, and NPU telemetry.
  stop        Gracefully stop a running server so ggml-xdna flushes stats.json.
  chat        OpenAI-compatible /v1/chat/completions client (single-shot or REPL).

Stdlib-only Python 3.10+. No third-party packages required.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

COHERCER_VERSION = "1.0.2"

PRESETS: dict[str, dict[str, Any]] = {
    "27b": {
        "name": "27b",
        "preferred_filename": "Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf",
        "globs": ("*27B*.gguf", "*27b*.gguf"),
        "profile": "qwen38-27b",
        "ngl": 36,
        "ctx": 16384,
        "kv_type": "q8_0",
        "alias": "qwen3.8-27b",
    },
    "9b": {
        "name": "9b",
        "preferred_filename": "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf",
        "globs": ("*9B*.gguf", "*9b*.gguf"),
        "profile": "qwen35-9b",
        "ngl": 16,
        "ctx": 32768,
        "kv_type": "q8_0",
        "alias": "qwen3.5-9b",
    },
}

KV_BPE: dict[str, float] = {
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

DEFAULT_CTX_TIERS: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536, 131072, 262144)

_GGUF_SCALAR_SIZES: dict[int, int] = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}

_GGUF_SCALAR_FMT: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


class CohercerError(RuntimeError):
    """Raised on user-facing configuration or runtime errors."""


class GgufMetadataError(CohercerError):
    """Raised when a GGUF file header cannot be parsed."""


# ---------------------------------------------------------------------------
# Portable Path & Tool Discovery Helpers
# ---------------------------------------------------------------------------
def get_repo_root() -> Path:
    """Return the repository root resolved relative to this script."""
    return Path(__file__).resolve().parents[2]


def discover_backend_so(repo_root: Path | None = None) -> Path:
    """Return path to libggml-xdna.so from GGML_BACKEND_PATH or repo build dir."""
    env_path = os.environ.get("GGML_BACKEND_PATH", "").strip()
    if env_path:
        first = env_path.split(os.pathsep)[0].strip()
        if first:
            return Path(first).expanduser()
    root = repo_root or get_repo_root()
    return root / "ggml-xdna" / "build" / "libggml-xdna.so"


def discover_llama_bin_dir(
    repo_root: Path | None = None,
    llama_dir: str | Path | None = None,
) -> Path | None:
    """Auto-discover directory containing llama.cpp binaries (llama-server/cli/bench)."""
    root = repo_root or get_repo_root()
    candidates: list[Path] = []
    if llama_dir:
        ld = Path(llama_dir).expanduser()
        candidates.extend([ld / "build" / "bin", ld / "bin", ld])
    env_llama = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if env_llama:
        ld = Path(env_llama).expanduser()
        candidates.extend([ld / "build" / "bin", ld / "bin", ld])
    candidates.extend([
        Path.home() / "llama.cpp" / "build" / "bin",
        root / "llama.cpp" / "build" / "bin",
    ])
    for tool in ("llama-server", "llama-cli", "llama-bench"):
        found = shutil.which(tool)
        if found:
            candidates.append(Path(found).resolve().parent)

    seen: set[Path] = set()
    for cand in candidates:
        resolved = cand
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_dir() and any((resolved / t).is_file() for t in ("llama-server", "llama-cli", "llama-bench")):
            return resolved
    return None


def discover_llama_binary(
    name: str,
    repo_root: Path | None = None,
    llama_dir: str | Path | None = None,
) -> Path | None:
    """Locate a specific llama.cpp executable such as llama-server, llama-cli, or llama-bench."""
    bin_dir = discover_llama_bin_dir(repo_root=repo_root, llama_dir=llama_dir)
    if bin_dir is not None:
        candidate = bin_dir / name
        if candidate.is_file():
            return candidate
    which_hit = shutil.which(name)
    if which_hit:
        return Path(which_hit)
    return None


def discover_llama_cpp_root(
    repo_root: Path | None = None,
    llama_dir: str | Path | None = None,
) -> Path | None:
    """Locate the llama.cpp source/build root directory when present."""
    root = repo_root or get_repo_root()
    candidates: list[Path] = []
    if llama_dir:
        candidates.append(Path(llama_dir).expanduser())
    env_llama = os.environ.get("LLAMA_CPP_DIR", "").strip()
    if env_llama:
        candidates.append(Path(env_llama).expanduser())
    candidates.extend([
        Path.home() / "llama.cpp",
        root / "llama.cpp",
    ])
    for cand in candidates:
        if (cand / "CMakeLists.txt").is_file() or (cand / "ggml" / "include").is_dir():
            return cand
    return None


def discover_models_dirs(repo_root: Path | None = None) -> list[Path]:
    """Return ordered list of model directories from COHERCER_MODELS_DIR and standard defaults."""
    root = repo_root or get_repo_root()
    raw_dirs: list[Path] = []
    env_models = os.environ.get("COHERCER_MODELS_DIR", "").strip()
    if env_models:
        for entry in env_models.split(os.pathsep):
            entry = entry.strip()
            if entry:
                raw_dirs.append(Path(entry).expanduser())
    raw_dirs.extend([
        Path.home() / "models",
        root / "models",
    ])
    out: list[Path] = []
    seen: set[str] = set()
    for d in raw_dirs:
        key = str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def get_state_dir() -> Path:
    """Return state directory for PID, server metadata, logs, and stats.json."""
    env_state = os.environ.get("COHERCER_STATE_DIR", "").strip()
    if env_state:
        return Path(env_state).expanduser()
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    if xdg_state:
        return Path(xdg_state).expanduser() / "cohercer"
    return Path.home() / ".local" / "state" / "cohercer"


def get_cache_dir() -> Path:
    """Return ggml-xdna cache directory containing compiled profiles and kernels."""
    env_cache = os.environ.get("GGML_XDNA_CACHE_DIR", "").strip()
    if env_cache:
        return Path(env_cache).expanduser()
    return Path.home() / ".cache" / "ggml-xdna"


def _match_preset_from_filename(model_path: Path) -> dict[str, Any] | None:
    name_lower = model_path.name.lower()
    if "27b" in name_lower:
        return PRESETS["27b"]
    if "9b" in name_lower:
        return PRESETS["9b"]
    return None


def _find_preset_gguf(preset: dict[str, Any], models_dirs: list[Path]) -> Path | None:
    """Return the first matching GGUF path for a built-in preset across models_dirs."""
    preferred = preset["preferred_filename"]
    for d in models_dirs:
        cand = d / preferred
        if cand.is_file():
            return cand

    for d in models_dirs:
        if not d.is_dir():
            continue
        for pat in preset["globs"]:
            matches = sorted(m for m in d.glob(pat) if m.is_file())
            if matches:
                return matches[0]
    return None


def select_auto_preset(mem_available_bytes: int | None, models_dirs: list[Path]) -> str:
    """Select '27b' or '9b' preset based on live MemAvailable and discovered GGUF models."""
    has_27b = _find_preset_gguf(PRESETS["27b"], models_dirs) is not None
    has_9b = _find_preset_gguf(PRESETS["9b"], models_dirs) is not None

    if mem_available_bytes is not None and mem_available_bytes >= 18 * _GIB and has_27b:
        return "27b"
    if (mem_available_bytes is None or mem_available_bytes >= 8 * _GIB) and has_9b:
        return "9b"

    searched = ", ".join(str(d) for d in models_dirs) if models_dirs else "<none>"
    found_parts = [
        f"27b={'found' if has_27b else 'missing'} (needs >= 18.00 GiB free)",
        f"9b={'found' if has_9b else 'missing'} (needs >= 8.00 GiB free)",
    ]
    raise CohercerError(
        f"Cannot auto-select preset with live MemAvailable={_fmt_gib(mem_available_bytes)}: "
        f"{', '.join(found_parts)}; searched: {searched}. "
        f"Close heavy applications, pass --preset <27b|9b> --force, or pass --model <path>."
    )


def resolve_model_and_preset(
    model_arg: str | None = None,
    preset_arg: str | None = None,
    models_dirs: list[Path] | None = None,
    allow_missing_explicit: bool = False,
    mem_available_bytes: int | None = None,
) -> tuple[Path, dict[str, Any] | None]:
    """Resolve a GGUF path and optional preset dictionary from --model and/or --preset."""
    dirs = models_dirs if models_dirs is not None else discover_models_dirs()

    chosen_preset: dict[str, Any] | None = None
    if preset_arg:
        key = preset_arg.strip().lower()
        if key == "auto":
            if not model_arg:
                eff_mem = (
                    mem_available_bytes
                    if mem_available_bytes is not None
                    else read_proc_meminfo().get("MemAvailable")
                )
                chosen_preset = PRESETS[select_auto_preset(eff_mem, dirs)]
        elif key not in PRESETS:
            raise CohercerError(
                f"Unknown preset {preset_arg!r} (expected one of: auto, {', '.join(PRESETS)})"
            )
        else:
            chosen_preset = PRESETS[key]

    if model_arg:
        key = model_arg.strip().lower()
        if key in PRESETS and chosen_preset is None and not Path(model_arg).exists():
            chosen_preset = PRESETS[key]
            model_arg = None

    if model_arg:
        p = Path(model_arg).expanduser()
        if not p.is_file():
            # Also search models_dirs if given a relative filename
            for d in dirs:
                cand = d / model_arg
                if cand.is_file():
                    p = cand
                    break
        if not p.is_file() and not allow_missing_explicit:
            raise CohercerError(f"Model file not found: {p}")
        if chosen_preset is None:
            chosen_preset = _match_preset_from_filename(p)
        return p, chosen_preset

    if chosen_preset is None:
        raise CohercerError("Specify --preset <auto|27b|9b> or --model <path-to-gguf>")

    found = _find_preset_gguf(chosen_preset, dirs)
    if found is not None:
        return found, chosen_preset

    preferred = chosen_preset["preferred_filename"]
    searched = ", ".join(str(d) for d in dirs)
    raise CohercerError(
        f"Preset {chosen_preset['name']!r} GGUF not found (looked for {preferred} or "
        f"{', '.join(chosen_preset['globs'])} in: {searched}). Pass --model <path> or set COHERCER_MODELS_DIR."
    )


# ---------------------------------------------------------------------------
# Host Telemetry & Sysfs Helpers
# ---------------------------------------------------------------------------
def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    txt = _read_text(path)
    if not txt:
        return None
    try:
        return int(txt, 0)
    except ValueError:
        return None


def read_proc_meminfo(path: str | Path = "/proc/meminfo") -> dict[str, int]:
    """Read MemTotal, MemAvailable, SwapTotal, SwapFree, and pinned metrics (in bytes) from /proc/meminfo."""
    out: dict[str, int] = {}
    p = Path(path)
    if not p.is_file():
        return out
    try:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree", "Unevictable", "Mlocked"):
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    unit = parts[1].lower() if len(parts) > 1 else "kb"
                    mult = 1024 if unit == "kb" else 1
                    out[key] = int(parts[0]) * mult
    except OSError:
        pass
    return out


def find_amdgpu_drm_device() -> Path | None:
    """Find the DRM card device sysfs directory exposing amdgpu mem_info_gtt_total."""
    drm_root = Path("/sys/class/drm")
    if not drm_root.is_dir():
        return None
    # Prefer card1 if present, else scan sorted card* entries.
    candidates = [drm_root / "card1" / "device"]
    for card in sorted(drm_root.glob("card[0-9]*")):
        dev = card / "device"
        if dev not in candidates:
            candidates.append(dev)
    for dev in candidates:
        if (dev / "mem_info_gtt_total").is_file():
            return dev
    return None


def read_gpu_memory_info(drm_device: Path | None = None) -> dict[str, int | None]:
    """Read GTT and VRAM total/used bytes from amdgpu DRM sysfs."""
    dev = drm_device or find_amdgpu_drm_device()
    if dev is None:
        return {
            "sysfs_path": None,
            "gtt_total_bytes": None,
            "gtt_used_bytes": None,
            "vram_total_bytes": None,
            "vram_used_bytes": None,
        }
    return {
        "sysfs_path": str(dev),
        "gtt_total_bytes": _read_int(dev / "mem_info_gtt_total"),
        "gtt_used_bytes": _read_int(dev / "mem_info_gtt_used"),
        "vram_total_bytes": _read_int(dev / "mem_info_vram_total"),
        "vram_used_bytes": _read_int(dev / "mem_info_vram_used"),
    }


def _run_bounded(argv: list[str], timeout: float = 5.0) -> tuple[int | None, str, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)


def _fmt_gib(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "n/a"
    return f"{nbytes / _GIB:.2f} GiB"


def _fmt_mib(nbytes: int | float | None) -> str:
    if nbytes is None:
        return "n/a"
    return f"{nbytes / _MIB:.1f} MiB"


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 Header-Only Metadata Parser
# ---------------------------------------------------------------------------
def _read_exact(fh: Any, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise GgufMetadataError(f"Unexpected EOF reading GGUF header (wanted {n} B, got {len(buf)} B)")
    return buf


def _read_gguf_str(fh: Any) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 32 * 1024 * 1024:
        raise GgufMetadataError(f"Implausible GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_gguf_str(fh: Any) -> None:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 32 * 1024 * 1024:
        raise GgufMetadataError(f"Implausible GGUF string length: {length}")
    fh.seek(length, os.SEEK_CUR)


def _read_or_skip_gguf_val(fh: Any, vtype: int, keep: bool) -> Any:
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        if not keep:
            fh.seek(size, os.SEEK_CUR)
            return None
        return struct.unpack(_GGUF_SCALAR_FMT[vtype], _read_exact(fh, size))[0]
    if vtype == 8:
        if not keep:
            _skip_gguf_str(fh)
            return None
        return _read_gguf_str(fh)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > 128 * 1024 * 1024:
            raise GgufMetadataError(f"Implausible GGUF array length: {count}")
        if elem_type in _GGUF_SCALAR_SIZES and (not keep or count > 64):
            fh.seek(count * _GGUF_SCALAR_SIZES[elem_type], os.SEEK_CUR)
            return None
        if not keep or count > 64:
            for _ in range(count):
                _read_or_skip_gguf_val(fh, elem_type, False)
            return None
        return [_read_or_skip_gguf_val(fh, elem_type, True) for _ in range(count)]
    raise GgufMetadataError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read GGUF v2/v3 header metadata without loading tensor weights or large tokenizer arrays."""
    p = Path(path)
    if not p.is_file():
        raise GgufMetadataError(f"GGUF file does not exist: {p}")
    with open(p, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise GgufMetadataError(f"{p}: bad GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise GgufMetadataError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            keep = not key.startswith("tokenizer.")
            val = _read_or_skip_gguf_val(fh, vtype, keep=keep)
            if keep and val is not None:
                metadata[key] = val

    return {
        "path": str(p),
        "file_size_bytes": p.stat().st_size,
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "metadata": metadata,
    }


# ---------------------------------------------------------------------------
# Context Budget Calculator
# ---------------------------------------------------------------------------
def compute_ctx_budget(
    gguf_meta: dict[str, Any],
    ngl: int | None = None,
    kv_types: tuple[str, ...] = ("q8_0", "f16", "q4_0"),
    gtt_total_bytes: int | None = None,
    mem_total_bytes: int | None = None,
    file_size_bytes: int | None = None,
    tiers: tuple[int, ...] = DEFAULT_CTX_TIERS,
    mem_available_bytes: int | None = None,
) -> dict[str, Any]:
    """Compute exact hybrid DeltaNet+GQA vs dense KV/state memory budgets across context tiers."""
    if "metadata" in gguf_meta and isinstance(gguf_meta["metadata"], dict):
        meta = gguf_meta["metadata"]
        fsize = int(file_size_bytes if file_size_bytes is not None else gguf_meta.get("file_size_bytes", 0))
        model_path = str(gguf_meta.get("path", "<model.gguf>"))
    else:
        meta = gguf_meta
        fsize = int(file_size_bytes or 0)
        model_path = "<model.gguf>"

    if gtt_total_bytes is None:
        gtt_total_bytes = read_gpu_memory_info().get("gtt_total_bytes")
    if mem_total_bytes is None or mem_available_bytes is None:
        meminfo = read_proc_meminfo()
        if mem_total_bytes is None:
            mem_total_bytes = meminfo.get("MemTotal")
        if mem_available_bytes is None:
            mem_available_bytes = meminfo.get("MemAvailable")

    arch = str(meta.get("general.architecture", "llama"))
    name = str(meta.get("general.name", Path(model_path).stem))
    context_length = int(meta.get(f"{arch}.context_length", 32768))
    block_count = int(meta.get(f"{arch}.block_count", 32))
    embedding_length = int(meta.get(f"{arch}.embedding_length", 4096))
    head_count = int(meta.get(f"{arch}.attention.head_count", 32))
    head_count_kv = int(meta.get(f"{arch}.attention.head_count_kv", head_count))
    default_head_dim = (embedding_length // head_count) if head_count > 0 else 128
    key_length = int(meta.get(f"{arch}.attention.key_length", default_head_dim))
    value_length = int(meta.get(f"{arch}.attention.value_length", key_length))
    full_attention_interval = int(meta.get(f"{arch}.full_attention_interval", 1) or 1)

    ssm_state_size = int(meta.get(f"{arch}.ssm.state_size", 0) or 0)
    ssm_inner_size = int(meta.get(f"{arch}.ssm.inner_size", 0) or 0)
    ssm_conv_kernel = int(meta.get(f"{arch}.ssm.conv_kernel", 0) or 0)
    ssm_group_count = int(meta.get(f"{arch}.ssm.group_count", 0) or 0)
    ssm_time_step_rank = int(meta.get(f"{arch}.ssm.time_step_rank", 0) or 0)

    is_hybrid_recurrent = full_attention_interval > 1
    if is_hybrid_recurrent:
        n_full_attn = block_count // full_attention_interval
        n_recurrent = block_count - n_full_attn
        fixed_state_per_layer = 4 * (
            ssm_inner_size * ssm_state_size
            + max(ssm_conv_kernel - 1, 0) * (ssm_inner_size + 2 * ssm_group_count * ssm_state_size)
        )
        fixed_state_bytes = n_recurrent * fixed_state_per_layer
    else:
        n_full_attn = block_count
        n_recurrent = 0
        fixed_state_per_layer = 0
        fixed_state_bytes = 0

    eff_ngl = block_count if ngl is None else max(0, min(int(ngl), block_count + 1))
    gpu_weights_bytes = int(round(fsize * (eff_ngl / (block_count + 1)))) if block_count >= 0 else 0
    gpu_layer_frac = (min(eff_ngl, block_count) / block_count) if block_count > 0 else 0.0
    overhead_bytes = 900 * _MIB

    gtt_guard_bytes = 512 * _MIB
    uma_guard_bytes = 2 * _GIB
    gtt_limit = (gtt_total_bytes - gtt_guard_bytes) if gtt_total_bytes is not None else None
    uma_limit = (mem_total_bytes - uma_guard_bytes) if mem_total_bytes is not None else None

    active_tiers = [t for t in tiers if t <= context_length]
    if not active_tiers and context_length > 0:
        active_tiers = [context_length]

    def _eval_kv(kv_t: str) -> dict[str, Any]:
        if kv_t not in KV_BPE:
            raise CohercerError(f"Unsupported kv_type {kv_t!r}; expected one of {tuple(KV_BPE)}")
        bpe = KV_BPE[kv_t]
        kv_bytes_per_token = n_full_attn * head_count_kv * (key_length * bpe + value_length * bpe)
        rows: list[dict[str, Any]] = []
        max_safe_ctx = 0
        max_tight_ctx = 0

        for ctx in active_tiers:
            kv_total_bytes = int(round(ctx * kv_bytes_per_token))
            gpu_kv_state_bytes = int(round((kv_total_bytes + fixed_state_bytes) * gpu_layer_frac))
            gpu_gtt_bytes = gpu_weights_bytes + gpu_kv_state_bytes + overhead_bytes
            uma_total_bytes = fsize + kv_total_bytes + fixed_state_bytes + overhead_bytes

            gtt_oom = gtt_limit is not None and gpu_gtt_bytes > gtt_limit
            uma_oom = uma_limit is not None and uma_total_bytes > uma_limit

            gtt_headroom = (gtt_limit - gpu_gtt_bytes) if gtt_limit is not None else None
            uma_headroom = (uma_limit - uma_total_bytes) if uma_limit is not None else None

            if gtt_oom or uma_oom:
                status = "OOM"
            else:
                tight_gtt = gtt_headroom is not None and gtt_limit is not None and (
                    gtt_headroom < 1 * _GIB or gtt_headroom < 0.10 * gtt_limit
                )
                tight_uma = uma_headroom is not None and uma_limit is not None and (
                    uma_headroom < 1 * _GIB or uma_headroom < 0.10 * uma_limit
                )
                status = "TIGHT" if (tight_gtt or tight_uma) else "SAFE"

            if status == "SAFE":
                max_safe_ctx = max(max_safe_ctx, ctx)
            if status in ("SAFE", "TIGHT"):
                max_tight_ctx = max(max_tight_ctx, ctx)

            rows.append({
                "ctx": ctx,
                "kv_total_bytes": kv_total_bytes,
                "gpu_gtt_bytes": gpu_gtt_bytes,
                "uma_total_bytes": uma_total_bytes,
                "gtt_headroom_bytes": gtt_headroom,
                "uma_headroom_bytes": uma_headroom,
                "status": status,
            })

        return {
            "kv_type": kv_t,
            "bpe": bpe,
            "kv_bytes_per_token": kv_bytes_per_token,
            "max_safe_ctx": max_safe_ctx,
            "max_usable_ctx": max_tight_ctx,
            "tiers": rows,
        }

    evaluations: dict[str, dict[str, Any]] = {kv_t: _eval_kv(kv_t) for kv_t in kv_types}

    # Ensure q8_0 & q4_0 recommendations are always computed even when user filtered kv_types.
    recommendations: dict[str, dict[str, int]] = {}
    for rec_kv in ("q8_0", "q4_0"):
        rec_ev = evaluations.get(rec_kv) or _eval_kv(rec_kv)
        recommendations[rec_kv] = {
            "safe_ctx": rec_ev["max_safe_ctx"],
            "usable_ctx": rec_ev["max_usable_ctx"],
        }

    return {
        "schema": "cohercer/ctx-budget/v1",
        "model": {
            "path": model_path,
            "name": name,
            "architecture": arch,
            "file_size_bytes": fsize,
            "context_length": context_length,
            "block_count": block_count,
            "embedding_length": embedding_length,
            "head_count": head_count,
            "head_count_kv": head_count_kv,
            "key_length": key_length,
            "value_length": value_length,
            "full_attention_interval": full_attention_interval,
            "is_hybrid_recurrent": is_hybrid_recurrent,
            "n_full_attn_layers": n_full_attn,
            "n_recurrent_layers": n_recurrent,
            "ssm_state_size": ssm_state_size,
            "ssm_inner_size": ssm_inner_size,
            "ssm_conv_kernel": ssm_conv_kernel,
            "ssm_group_count": ssm_group_count,
            "ssm_time_step_rank": ssm_time_step_rank,
            "fixed_state_per_layer_bytes": fixed_state_per_layer,
            "fixed_state_total_bytes": fixed_state_bytes,
        },
        "offload": {
            "ngl": eff_ngl,
            "gpu_weights_bytes": gpu_weights_bytes,
            "gpu_layer_fraction": round(gpu_layer_frac, 4),
            "overhead_bytes": overhead_bytes,
        },
        "host": {
            "gtt_total_bytes": gtt_total_bytes,
            "gtt_limit_bytes": gtt_limit,
            "mem_total_bytes": mem_total_bytes,
            "mem_available_bytes": mem_available_bytes,
            "uma_limit_bytes": uma_limit,
        },
        "evaluations": evaluations,
        "recommendations": recommendations,
    }


def check_serve_memory_preflight(
    model_path: str | Path,
    ngl: int,
    ctx: int,
    kv_type: str,
    mem_available_bytes: int | None = None,
    gtt_total_bytes: int | None = None,
    swap_free_bytes: int | None = None,
) -> dict[str, Any]:
    """Verify live MemAvailable and GTT headroom before launching llama-server."""
    if mem_available_bytes is None:
        meminfo = read_proc_meminfo()
        mem_available_bytes = meminfo.get("MemAvailable")
        if swap_free_bytes is None:
            swap_free_bytes = meminfo.get("SwapFree")
    if gtt_total_bytes is None:
        gtt_total_bytes = read_gpu_memory_info().get("gtt_total_bytes")

    gguf_meta = parse_gguf_metadata(model_path)
    budget = compute_ctx_budget(
        gguf_meta,
        ngl=ngl,
        kv_types=(kv_type,),
        gtt_total_bytes=gtt_total_bytes,
        tiers=(ctx,),
        mem_available_bytes=mem_available_bytes,
    )
    tiers = budget["evaluations"][kv_type]["tiers"]
    if not tiers:
        raise CohercerError(f"Unable to evaluate memory budget for ctx={ctx}, kv_type={kv_type!r}")
    row = tiers[0]
    gpu_gtt_bytes = int(row["gpu_gtt_bytes"])
    uma_total_bytes = int(row["uma_total_bytes"])
    host_gtt_total = budget["host"]["gtt_total_bytes"]

    gtt_limit = (host_gtt_total - 512 * _MIB) if host_gtt_total is not None else None
    if gtt_limit is not None and gpu_gtt_bytes > gtt_limit:
        raise CohercerError(
            f"Preflight GTT check failed: estimated GPU GTT {_fmt_gib(gpu_gtt_bytes)} exceeds "
            f"usable GTT limit {_fmt_gib(gtt_limit)} (total {_fmt_gib(host_gtt_total)} - 512 MiB guard). "
            f"Lower --ngl, lower --ctx, switch KV cache (-ctk/-ctv q4_0), or pass --force to override."
        )

    uma_safe_limit = (mem_available_bytes - 768 * _MIB) if mem_available_bytes is not None else None
    if uma_safe_limit is not None and uma_total_bytes > uma_safe_limit:
        swap_hint = ""
        if swap_free_bytes is not None and swap_free_bytes >= 4 * _GIB:
            swap_hint = (
                f" SwapFree: {_fmt_gib(swap_free_bytes)} — pass --force to allow swapping idle desktop pages."
            )
        raise CohercerError(
            f"Preflight OOM check failed: estimated UMA {_fmt_gib(uma_total_bytes)} exceeds "
            f"safe live MemAvailable headroom {_fmt_gib(uma_safe_limit)} "
            f"(free RAM {_fmt_gib(mem_available_bytes)} - 768 MiB guard). "
            f"Proceeding risks Linux OOM-killing active desktop/IDE processes. "
            f"Try './cohercer serve --preset 9b --ctx 32768', close heavy apps, "
            f"lower --ctx, or pass --force to override.{swap_hint}"
        )

    return {
        "ok": True,
        "model_path": str(model_path),
        "ngl": ngl,
        "ctx": ctx,
        "kv_type": kv_type,
        "gpu_gtt_bytes": gpu_gtt_bytes,
        "gtt_total_bytes": host_gtt_total,
        "gtt_limit_bytes": gtt_limit,
        "uma_total_bytes": uma_total_bytes,
        "mem_available_bytes": mem_available_bytes,
        "swap_free_bytes": swap_free_bytes,
        "uma_safe_limit_bytes": uma_safe_limit,
    }


# ---------------------------------------------------------------------------
# Command / Payload Builders (cleanly unit-testable)
# ---------------------------------------------------------------------------
def build_serve_command(
    llama_server: str | Path,
    model_path: str | Path,
    backend_so: str | Path,
    state_dir: str | Path,
    ngl: int,
    ctx: int,
    kv_type: str = "q8_0",
    host: str = "127.0.0.1",
    port: int = 8080,
    alias: str | None = None,
    profile: str = "auto",
    reasoning: str | None = None,
    reasoning_format: str | None = "deepseek",
    ubatch: int = 512,
    batch: int = 2048,
    parallel: int = 1,
    webui: bool = True,
    log_level: str | int | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Build exact llama-server argv and GGML_XDNA_* environment for hybrid Vulkan0+XDNA0 serving."""
    sdir = Path(state_dir)
    stats_out = sdir / "stats.json"

    # -dev Vulkan0 is required so unmodified llama-server calls ggml_backend_load_all()
    # and discovers libggml-xdna.so via GGML_BACKEND_PATH. Never pass --mlock.
    argv: list[str] = [
        str(llama_server),
        "-m", str(model_path),
        "-dev", "Vulkan0",
        "-ngl", str(int(ngl)),
        "-c", str(int(ctx)),
        "-fa", "on",
        "-ctk", kv_type,
        "-ctv", kv_type,
        "-ub", str(int(ubatch)),
        "-b", str(int(batch)),
        "-np", str(int(parallel)),
        "--host", host,
        "--port", str(int(port)),
        "--jinja",
        "--webui" if webui else "--no-webui",
    ]
    if alias:
        argv.extend(["--alias", alias])
    if reasoning:
        argv.extend(["--reasoning", reasoning])
    if reasoning_format:
        argv.extend(["--reasoning-format", reasoning_format])
    if extra_args:
        for item in extra_args:
            if item == "--mlock":
                raise CohercerError("--mlock is forbidden for unified-memory APU hybrid serving")
            argv.append(item)

    eff_log_level = str(log_level) if log_level is not None else os.environ.get("GGML_XDNA_LOG_LEVEL", "2")
    env = {
        "GGML_BACKEND_PATH": str(backend_so),
        "GGML_XDNA_MODE": "accel",
        "GGML_XDNA_PROFILE": profile or "auto",
        "GGML_XDNA_FAST_MATH": "1",
        "GGML_XDNA_STATS": "1",
        "GGML_XDNA_STATS_OUT": str(stats_out),
        "GGML_XDNA_LOG_LEVEL": eff_log_level,
    }
    return {
        "argv": argv,
        "env": env,
        "stats_out": str(stats_out),
    }


def build_opencode_provider_config(
    host: str = "127.0.0.1",
    port: int = 8080,
    ctx_27b: int = 32768,
    ctx_9b: int = 32768,
    output_limit: int = 8192,
) -> dict[str, Any]:
    """Build an OpenCode v2 ProviderConfig mapping OpenAI-compatible requests to local cohercer."""
    base_url = f"http://{host}:{int(port)}/v1"
    return {
        "name": "cohercer (NPU+iGPU llama.cpp)",
        "npm": "@ai-sdk/openai-compatible",
        "options": {
            "baseURL": base_url,
            "apiKey": "cohercer-local",
            "timeout": False,
            "headerTimeout": False,
        },
        "models": {
            "qwen3.8-27b": {
                "name": "Qwen 3.8 27B (XDNA2 NPU + Vulkan iGPU)",
                "reasoning": True,
                "tool_call": True,
                "interleaved": {"field": "reasoning_content"},
                "limit": {"context": int(ctx_27b), "output": int(output_limit)},
                "modalities": {"input": ["text"], "output": ["text"]},
            },
            "qwen3.5-9b": {
                "name": "Qwen 3.5 9B (XDNA2 NPU + Vulkan iGPU)",
                "reasoning": True,
                "tool_call": True,
                "interleaved": {"field": "reasoning_content"},
                "limit": {"context": int(ctx_9b), "output": int(output_limit)},
                "modalities": {"input": ["text"], "output": ["text"]},
            },
        },
    }


def _strip_jsonc_comments(raw: str) -> str:
    """Strip // and /* */ comments plus trailing commas outside JSON strings for JSONC parsing."""
    out: list[str] = []
    i = 0
    n = len(raw)
    in_string = False
    while i < n:
        ch = raw[i]
        if in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(raw[i + 1])
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "/":
            i += 2
            while i < n and raw[i] not in ("\n", "\r"):
                i += 1
            continue
        if ch == "/" and i + 1 < n and raw[i + 1] == "*":
            i += 2
            while i + 1 < n and not (raw[i] == "*" and raw[i + 1] == "/"):
                i += 1
            i = min(i + 2, n)
            continue
        out.append(ch)
        i += 1
    no_comments = "".join(out)
    # Remove trailing commas before } or ] outside strings safely.
    cleaned: list[str] = []
    in_string = False
    j = 0
    m = len(no_comments)
    while j < m:
        ch = no_comments[j]
        if in_string:
            cleaned.append(ch)
            if ch == "\\" and j + 1 < m:
                cleaned.append(no_comments[j + 1])
                j += 2
                continue
            if ch == '"':
                in_string = False
            j += 1
            continue
        if ch == '"':
            in_string = True
            cleaned.append(ch)
            j += 1
            continue
        if ch == ",":
            k = j + 1
            while k < m and no_comments[k] in (" ", "\t", "\r", "\n"):
                k += 1
            if k < m and no_comments[k] in ("}", "]"):
                j += 1
                continue
        cleaned.append(ch)
        j += 1
    return "".join(cleaned)


def write_opencode_config(
    config_path: str | Path,
    provider_cfg: dict[str, Any],
    set_default_model: str | None = None,
) -> Path:
    """Merge the cohercer provider block into an OpenCode JSON/JSONC config file cleanly."""
    cfg_file = Path(config_path).expanduser()
    data: dict[str, Any] = {}
    if cfg_file.is_file():
        raw = cfg_file.read_text(encoding="utf-8", errors="replace").strip()
        if raw:
            try:
                parsed = json.loads(_strip_jsonc_comments(raw))
            except json.JSONDecodeError as exc:
                raise CohercerError(f"Failed to parse existing OpenCode config {cfg_file}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise CohercerError(f"Expected JSON object in {cfg_file}, found {type(parsed).__name__}")
            data = parsed

    if "$schema" not in data:
        data["$schema"] = "https://opencode.ai/config.json"

    providers = data.get("provider")
    if providers is None:
        providers = {}
        data["provider"] = providers
    elif not isinstance(providers, dict):
        raise CohercerError(f"Expected 'provider' object in {cfg_file}")

    providers["cohercer"] = provider_cfg
    if set_default_model:
        data["model"] = (
            set_default_model if "/" in set_default_model else f"cohercer/{set_default_model}"
        )

    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return cfg_file


def build_chat_payload(
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int = 1024,
    temperature: float = 0.7,
    no_think: bool = False,
) -> dict[str, Any]:
    """Build an OpenAI-compatible /v1/chat/completions request body."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "stream": False,
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


# ---------------------------------------------------------------------------
# NPU Stats Summarizer (ggml-xdna-stats-v1)
# ---------------------------------------------------------------------------
def parse_stats_json(stats_path: str | Path) -> dict[str, Any] | None:
    """Load and enrich ggml-xdna-stats-v1 JSON telemetry if present."""
    p = Path(stats_path)
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    flops = int(raw.get("npu_t1_flops", 0) or 0)
    wall_us = int(raw.get("npu_t1_us", 0) or 0)
    kernel_us = int(raw.get("npu_t1_kernel_us", 0) or 0)
    wall_tflops = round(flops / (wall_us * 1e6), 3) if wall_us > 0 else 0.0
    kernel_tflops = round(flops / (kernel_us * 1e6), 3) if kernel_us > 0 else 0.0

    return {
        "path": str(p),
        "schema": raw.get("schema"),
        "profile": raw.get("profile"),
        "fast_math": bool(raw.get("fast_math")),
        "accel_mode": bool(raw.get("accel_mode")),
        "npu_t1_dispatches": int(raw.get("npu_t1_dispatches", 0) or 0),
        "npu_t1_slices": int(raw.get("npu_t1_slices", 0) or 0),
        "npu_t1_flops": flops,
        "npu_t1_us": wall_us,
        "npu_t1_kernel_us": kernel_us,
        "t1_avg_tflops": wall_tflops,
        "t1_kernel_tflops": kernel_tflops,
        "cpu_fallbacks_no_bundle": int(raw.get("cpu_fallbacks_no_bundle", 0) or 0),
        "cpu_fallbacks_other": int(raw.get("cpu_fallbacks_other", 0) or 0),
        "hw_faults": int(raw.get("hw_faults", 0) or 0),
        "per_shape": raw.get("per_shape") or {},
    }


def _print_stats_summary(stats: dict[str, Any]) -> None:
    print(
        f"NPU stats ({stats.get('profile', 'unknown')}, fast_math={stats.get('fast_math')}): "
        f"npu_t1_dispatches={stats['npu_t1_dispatches']}, "
        f"slices={stats['npu_t1_slices']}, "
        f"t1_avg_tflops={stats['t1_avg_tflops']:.3f} wall / {stats['t1_kernel_tflops']:.3f} kernel, "
        f"cpu_fallbacks_no_bundle={stats['cpu_fallbacks_no_bundle']}, "
        f"cpu_fallbacks_other={stats['cpu_fallbacks_other']}, "
        f"hw_faults={stats['hw_faults']}"
    )


# ---------------------------------------------------------------------------
# Subcommand: doctor
# ---------------------------------------------------------------------------
def _probe_xrt_smi() -> dict[str, Any]:
    xrt_smi = shutil.which("xrt-smi")
    sysfs_accel = Path("/sys/class/accel/accel0/device")
    info: dict[str, Any] = {
        "xrt_smi_path": xrt_smi,
        "available": xrt_smi is not None,
        "xrt_version": None,
        "amdxdna_version": None,
        "npu_fw_version": _read_text(sysfs_accel / "fw_version"),
        "bdf": None,
        "device_name": _read_text(sysfs_accel / "vbnv"),
        "power_mode": None,
    }
    if xrt_smi is None:
        return info

    rc_v, out_v, err_v = _run_bounded([xrt_smi, "--version"], timeout=5.0)
    for line in (out_v + "\n" + err_v).splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k, v = k.strip(), v.strip()
        if k == "Version" and v:
            info["xrt_version"] = v
        elif k == "amdxdna Version" and v:
            info["amdxdna_version"] = v
        elif k == "NPU Firmware Version" and v:
            info["npu_fw_version"] = v

    rc_e, out_e, err_e = _run_bounded([xrt_smi, "examine"], timeout=6.0)
    combined_e = out_e + "\n" + err_e
    if rc_e == 0 or out_e:
        m_bdf = re.search(r"\[([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F])\]\s*\|\s*([^|\n]+)", combined_e)
        if m_bdf:
            info["bdf"] = m_bdf.group(1).strip()
            info["device_name"] = m_bdf.group(2).strip()

    if info["bdf"]:
        rc_d, out_d, err_d = _run_bounded([xrt_smi, "examine", "-r", "all", "-d", info["bdf"]], timeout=6.0)
        if rc_d == 0 or out_d:
            for line in (out_d + "\n" + err_d).splitlines():
                m_pm = re.match(r"^\s*Power Mode\s*:\s*(.+?)\s*$", line, re.IGNORECASE)
                if m_pm:
                    info["power_mode"] = m_pm.group(1).strip()
                m_nm = re.match(r"^\s*Name\s*:\s*(.+?)\s*$", line)
                if m_nm and not info["device_name"]:
                    info["device_name"] = m_nm.group(1).strip()
    return info


def collect_doctor_report() -> dict[str, Any]:
    """Gather full local environment, hardware, driver, binary, profile, and model checks."""
    repo_root = get_repo_root()
    accel_dev = Path("/dev/accel/accel0")
    accel_exists = accel_dev.exists()
    accel_rw = accel_exists and os.access(accel_dev, os.R_OK | os.W_OK)

    xrt_info = _probe_xrt_smi()
    gpu_mem = read_gpu_memory_info()
    meminfo = read_proc_meminfo()

    disk_paths: dict[str, Any] = {}
    for label, target in (("repo", repo_root), ("root", Path("/")), ("home", Path.home())):
        try:
            du = shutil.disk_usage(target)
            disk_paths[label] = {
                "path": str(target),
                "total_bytes": du.total,
                "free_bytes": du.free,
            }
        except OSError:
            disk_paths[label] = {"path": str(target), "total_bytes": None, "free_bytes": None}

    binaries: dict[str, Any] = {}
    for bname in ("llama-server", "llama-cli", "llama-bench"):
        bp = discover_llama_binary(bname, repo_root=repo_root)
        binaries[bname] = {"path": str(bp) if bp else None, "found": bp is not None}

    backend_so = discover_backend_so(repo_root=repo_root)
    backend_info = {
        "path": str(backend_so),
        "found": backend_so.is_file(),
        "size_bytes": backend_so.stat().st_size if backend_so.is_file() else None,
    }

    cache_dir = get_cache_dir()
    profiles_dir = cache_dir / "profiles"
    compiled_profiles: list[dict[str, Any]] = []
    if profiles_dir.is_dir():
        for pdir in sorted(d for d in profiles_dir.iterdir() if d.is_dir()):
            xclbins = sorted(pdir.glob("*.xclbin"))
            compiled_profiles.append({
                "name": pdir.name,
                "path": str(pdir),
                "xclbin_count": len(xclbins),
                "has_manifest": (pdir / "profile_manifest.json").is_file(),
            })

    models_dirs = discover_models_dirs(repo_root=repo_root)
    discovered_models: list[dict[str, Any]] = []
    seen_models: set[Path] = set()
    for mdir in models_dirs:
        if not mdir.is_dir():
            continue
        for gguf in sorted(mdir.glob("*.gguf")):
            if gguf.is_file() and gguf not in seen_models:
                seen_models.add(gguf)
                discovered_models.append({
                    "name": gguf.name,
                    "path": str(gguf),
                    "size_bytes": gguf.stat().st_size,
                })

    checks_ok = (
        accel_rw
        and xrt_info["available"]
        and backend_info["found"]
        and binaries["llama-server"]["found"]
    )
    return {
        "schema": "cohercer/doctor/v1",
        "ok": checks_ok,
        "kernel": {
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "npu": {
            "accel_device": str(accel_dev),
            "exists": accel_exists,
            "rw_accessible": accel_rw,
            **xrt_info,
        },
        "gpu_vulkan": gpu_mem,
        "host_ram": {
            "mem_total_bytes": meminfo.get("MemTotal"),
            "mem_available_bytes": meminfo.get("MemAvailable"),
        },
        "disk": disk_paths,
        "binaries": binaries,
        "backend": backend_info,
        "cache_dir": str(cache_dir),
        "profiles": compiled_profiles,
        "models_dirs": [str(d) for d in models_dirs],
        "models": discovered_models,
    }


def cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report()
    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 1

    def mark(ok: bool) -> str:
        return "[OK]" if ok else "[FAIL]"

    npu = report["npu"]
    gpu = report["gpu_vulkan"]
    ram = report["host_ram"]
    print(f"cohercer doctor (v{COHERCER_VERSION})")
    print(f"  [OK]   Kernel          : {report['kernel']['release']} ({report['kernel']['machine']})")
    print(
        f"  {mark(npu['rw_accessible']):<6} /dev/accel/accel0: "
        f"{'read/write accessible' if npu['rw_accessible'] else ('present (no RW perm)' if npu['exists'] else 'missing')}"
    )
    print(
        f"  {mark(npu['available']):<6} xrt-smi         : "
        f"{npu.get('device_name') or 'unavailable'} "
        f"(XRT {npu.get('xrt_version') or '?'}, fw {npu.get('npu_fw_version') or '?'}, "
        f"power={npu.get('power_mode') or '?'})"
    )
    print(
        f"  {mark(gpu['gtt_total_bytes'] is not None):<6} Vulkan GTT/VRAM : "
        f"GTT {_fmt_gib(gpu['gtt_used_bytes'])} / {_fmt_gib(gpu['gtt_total_bytes'])}, "
        f"VRAM {_fmt_mib(gpu['vram_used_bytes'])} / {_fmt_mib(gpu['vram_total_bytes'])}"
    )
    print(
        f"  {mark(ram['mem_total_bytes'] is not None):<6} Host RAM        : "
        f"avail {_fmt_gib(ram['mem_available_bytes'])} / total {_fmt_gib(ram['mem_total_bytes'])}"
    )
    disk = report["disk"]
    print(
        f"  [INFO] Disk Free       : "
        f"repo {_fmt_gib(disk['repo']['free_bytes'])}, "
        f"/ {_fmt_gib(disk['root']['free_bytes'])}, "
        f"home {_fmt_gib(disk['home']['free_bytes'])}"
    )
    for bname, binfo in report["binaries"].items():
        print(f"  {mark(binfo['found']):<6} {bname:<15} : {binfo['path'] or 'not found'}")
    bk = report["backend"]
    size_note = f" ({bk['size_bytes'] // 1024} KiB)" if bk["size_bytes"] else ""
    print(f"  {mark(bk['found']):<6} libggml-xdna.so : {bk['path']}{size_note}")

    if report["profiles"]:
        prof_str = ", ".join(f"{p['name']} ({p['xclbin_count']} xclbins)" for p in report["profiles"])
    else:
        prof_str = f"none in {report['cache_dir']}/profiles"
    print(f"  [INFO] T1 Profiles     : {prof_str}")

    if report["models"]:
        print(f"  [INFO] GGUF Models ({len(report['models'])}):")
        for m in report["models"]:
            print(f"           - {m['name']} ({_fmt_gib(m['size_bytes'])})")
    else:
        print(f"  [WARN] GGUF Models     : none found in {', '.join(report['models_dirs'])}")

    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# Subcommand: ctx-budget
# ---------------------------------------------------------------------------
def cmd_ctx_budget(args: argparse.Namespace) -> int:
    models_dirs = discover_models_dirs()
    model_path, matched_preset = resolve_model_and_preset(
        model_arg=args.model,
        preset_arg=None,
        models_dirs=models_dirs,
    )
    gguf_meta = parse_gguf_metadata(model_path)

    if args.ngl is not None:
        ngl = args.ngl
    elif matched_preset is not None:
        ngl = int(matched_preset["ngl"])
    else:
        arch = gguf_meta["metadata"].get("general.architecture", "llama")
        ngl = int(gguf_meta["metadata"].get(f"{arch}.block_count", 32))

    kv_types = ("q8_0", "f16", "q4_0") if args.kv_type == "all" else (args.kv_type,)
    budget = compute_ctx_budget(gguf_meta, ngl=ngl, kv_types=kv_types)

    if args.json:
        print(json.dumps(budget, indent=2))
        return 0

    m = budget["model"]
    off = budget["offload"]
    h = budget["host"]
    print(f"Model        : {m['name']} ({Path(m['path']).name})")
    print(
        f"Architecture : {m['architecture']} | file={_fmt_gib(m['file_size_bytes'])} | "
        f"blocks={m['block_count']} | max_ctx={m['context_length']} | ngl={off['ngl']}"
    )
    if m["is_hybrid_recurrent"]:
        print(
            f"Attention    : Hybrid {m['full_attention_interval']}:1 "
            f"({m['n_full_attn_layers']} full GQA-kv={m['head_count_kv']} + "
            f"{m['n_recurrent_layers']} recurrent SSM, fixed state={_fmt_mib(m['fixed_state_total_bytes'])})"
        )
    else:
        print(f"Attention    : Dense ({m['n_full_attn_layers']} attn layers, kv_heads={m['head_count_kv']})")
    print(
        f"Host Limits  : GTT total={_fmt_gib(h['gtt_total_bytes'])} (usable={_fmt_gib(h['gtt_limit_bytes'])}), "
        f"UMA total={_fmt_gib(h['mem_total_bytes'])} (usable={_fmt_gib(h['uma_limit_bytes'])}, "
        f"avail={_fmt_gib(h['mem_available_bytes'])})"
    )
    print(
        f"Base GPU GTT : weights={_fmt_gib(off['gpu_weights_bytes'])} + "
        f"overhead={_fmt_mib(off['overhead_bytes'])}"
    )

    for kv_t, ev in budget["evaluations"].items():
        print(f"\nKV Type: {kv_t} ({ev['kv_bytes_per_token'] / 1024:.2f} KiB/tok)")
        print(f"  {'Context':>8}  {'KV Total':>10}  {'GPU GTT':>10}  {'Total UMA':>10}  {'Status':<6}")
        print(f"  {'-'*8}  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*6}")
        for row in ev["tiers"]:
            kv_str = _fmt_mib(row["kv_total_bytes"]) if row["kv_total_bytes"] < _GIB else _fmt_gib(row["kv_total_bytes"])
            print(
                f"  {row['ctx']:>8}  {kv_str:>10}  "
                f"{_fmt_gib(row['gpu_gtt_bytes']):>10}  "
                f"{_fmt_gib(row['uma_total_bytes']):>10}  {row['status']:<6}"
            )

    rec8 = budget["recommendations"]["q8_0"]
    rec4 = budget["recommendations"]["q4_0"]
    print(
        f"\nRecommended max safe ctx: "
        f"q8_0={rec8['safe_ctx']} (tight up to {rec8['usable_ctx']}), "
        f"q4_0={rec4['safe_ctx']} (tight up to {rec4['usable_ctx']})"
    )
    mem_avail = h.get("mem_available_bytes")
    if mem_avail is not None:
        safe_tight_umas = [
            row["uma_total_bytes"]
            for ev in budget["evaluations"].values()
            for row in ev["tiers"]
            if row["status"] in ("SAFE", "TIGHT")
        ]
        min_uma = min(safe_tight_umas) if safe_tight_umas else None
        max_uma = max(safe_tight_umas) if safe_tight_umas else None
        if min_uma is not None and mem_avail - 768 * _MIB < min_uma:
            print(
                f"Note: Live desktop RAM leaves {_fmt_gib(mem_avail)} free vs "
                f"{_fmt_gib(h['uma_limit_bytes'])} clean-boot UMA capacity "
                f"(tighter than {_fmt_gib(min_uma)} minimum SAFE tier); use '--preset 9b' or close heavy apps."
            )
        elif max_uma is not None and mem_avail - 768 * _MIB < max_uma:
            print(
                f"Note: Live desktop RAM leaves {_fmt_gib(mem_avail)} free vs "
                f"{_fmt_gib(h['uma_limit_bytes'])} clean-boot UMA capacity "
                f"(high-context tiers above {_fmt_gib(mem_avail - 768 * _MIB)} may require closing heavy apps)."
            )
    return 0


# ---------------------------------------------------------------------------
# Subcommand: install
# ---------------------------------------------------------------------------
def build_install_plan(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Build ordered installation, test, IRON setup, and profile compilation steps."""
    repo_root = get_repo_root()
    src_dir = repo_root / "ggml-xdna"
    build_dir = Path(args.build_dir).expanduser() if args.build_dir else (src_dir / "build")
    llama_root = discover_llama_cpp_root(repo_root=repo_root, llama_dir=args.llama_dir)

    cmake_cfg = [
        "cmake",
        "-B", str(build_dir),
        "-S", str(src_dir),
        "-DCMAKE_BUILD_TYPE=Release",
    ]
    if llama_root is not None:
        cmake_cfg.append(f"-DLLAMA_CPP_DIR={llama_root}")
    elif args.llama_dir:
        cmake_cfg.append(f"-DLLAMA_CPP_DIR={Path(args.llama_dir).expanduser()}")

    jobs = str(os.cpu_count() or 4)
    steps: list[dict[str, Any]] = [
        {"name": "cmake-configure", "argv": cmake_cfg},
        {"name": "cmake-build", "argv": ["cmake", "--build", str(build_dir), f"-j{jobs}"]},
    ]
    if not args.skip_tests:
        steps.append({
            "name": "ctest",
            "argv": ["ctest", "--test-dir", str(build_dir), "--output-on-failure"],
        })
    if args.setup_iron:
        steps.append({
            "name": "setup-iron",
            "argv": ["bash", str(src_dir / "scripts" / "setup_ironenv.sh"), "--install", "--yes"],
        })
    if args.build_profile:
        prof_arg = args.build_profile
        prof_script = src_dir / "scripts" / "build_model_profile.py"
        if Path(prof_arg).expanduser().is_file():
            cmd = [sys.executable, str(prof_script), "--gguf", str(Path(prof_arg).expanduser()), "--write-manifest"]
        else:
            cmd = [sys.executable, str(prof_script), "--profile", prof_arg, "--write-manifest"]
        steps.append({"name": "build-profile", "argv": cmd})
    return steps


def cmd_install(args: argparse.Namespace) -> int:
    steps = build_install_plan(args)
    if args.dry_run:
        print("cohercer install --dry-run (no files modified):")
        for idx, step in enumerate(steps, start=1):
            print(f"  [{idx}] {step['name']}: {' '.join(step['argv'])}")
        return 0

    for idx, step in enumerate(steps, start=1):
        print(f"[{idx}/{len(steps)}] Running {step['name']}: {' '.join(step['argv'])}")
        proc = subprocess.run(step["argv"], check=False)
        if proc.returncode != 0:
            raise CohercerError(f"Step {step['name']} failed with exit code {proc.returncode}")
    print("Install completed successfully.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: serve / status / stop
# ---------------------------------------------------------------------------
def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    comm = _read_text(Path(f"/proc/{pid}/comm"))
    if comm is not None and "llama-server" not in comm:
        cmdline = _read_text(Path(f"/proc/{pid}/cmdline")) or ""
        if "llama-server" not in cmdline:
            return False
    return True


def _read_server_state(state_dir: Path) -> tuple[int | None, dict[str, Any] | None]:
    pid_file = state_dir / "server.pid"
    meta_file = state_dir / "server.json"
    pid: int | None = None
    if pid_file.is_file():
        txt = _read_text(pid_file)
        if txt and txt.isdigit():
            pid = int(txt)
    meta: dict[str, Any] | None = None
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = None
    return pid, meta


def _http_get_json(url: str, timeout: float = 2.0) -> tuple[int | None, Any]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as err:
        code = err.code
        err.close()
        return code, None
    except (urllib.error.URLError, OSError, TimeoutError):
        return None, None


def _tail_file(path: Path, lines: int = 30) -> str:
    if not path.is_file():
        return ""
    try:
        all_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(all_lines[-lines:])
    except OSError:
        return ""


def cmd_serve(args: argparse.Namespace) -> int:
    repo_root = get_repo_root()
    state_dir = get_state_dir()
    models_dirs = discover_models_dirs(repo_root=repo_root)

    eff_preset_arg = args.preset if args.preset is not None else ("auto" if args.model is None else None)
    try:
        model_path, preset = resolve_model_and_preset(
            model_arg=args.model,
            preset_arg=eff_preset_arg,
            models_dirs=models_dirs,
            allow_missing_explicit=bool(args.dry_run),
        )
    except CohercerError:
        if args.dry_run and eff_preset_arg == "auto" and args.model is None:
            # Keep --dry-run completely non-blocking on live RAM even when MemAvailable < 8 GiB.
            fallback_preset = select_auto_preset(None, models_dirs)
            model_path, preset = resolve_model_and_preset(
                model_arg=None,
                preset_arg=fallback_preset,
                models_dirs=models_dirs,
                allow_missing_explicit=True,
            )
        else:
            raise

    ngl = args.ngl if args.ngl is not None else (int(preset["ngl"]) if preset else 32)
    ctx = args.ctx if args.ctx is not None else (int(preset["ctx"]) if preset else 16384)
    kv_type = args.kv_type if args.kv_type is not None else (str(preset["kv_type"]) if preset else "q8_0")
    profile = args.profile if args.profile is not None else (str(preset["profile"]) if preset else "auto")
    alias = args.alias if args.alias is not None else (str(preset["alias"]) if preset else model_path.stem)

    if not args.dry_run and not args.force:
        check_serve_memory_preflight(
            model_path=model_path,
            ngl=ngl,
            ctx=ctx,
            kv_type=kv_type,
        )

    backend_so = discover_backend_so(repo_root=repo_root)
    if not backend_so.is_file() and not args.dry_run:
        raise CohercerError(f"Backend plugin not found at {backend_so}; run ./cohercer install first.")

    llama_server = discover_llama_binary("llama-server", repo_root=repo_root)
    if llama_server is None:
        if args.dry_run:
            llama_server = Path("llama-server")
        else:
            raise CohercerError("llama-server binary not found; set LLAMA_CPP_DIR or add llama-server to PATH.")

    plan = build_serve_command(
        llama_server=llama_server,
        model_path=model_path,
        backend_so=backend_so,
        state_dir=state_dir,
        ngl=ngl,
        ctx=ctx,
        kv_type=kv_type,
        host=args.host,
        port=args.port,
        alias=alias,
        profile=profile,
        reasoning=args.reasoning,
        reasoning_format=args.reasoning_format,
        ubatch=args.ubatch,
        batch=args.batch,
        parallel=args.parallel,
        webui=not args.no_webui,
        extra_args=args.extra_arg,
    )

    if args.dry_run:
        summary = {
            "schema": "cohercer/serve-plan/v1",
            "dry_run": True,
            "mode": "daemon" if args.daemon else "foreground",
            "preset": preset["name"] if preset else None,
            "model": str(model_path),
            "profile": profile,
            "ngl": ngl,
            "ctx": ctx,
            "kv_type": kv_type,
            "reasoning_format": args.reasoning_format,
            "host": args.host,
            "port": args.port,
            "alias": alias,
            "env": plan["env"],
            "argv": plan["argv"],
        }
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("cohercer serve --dry-run (no process started, state_dir untouched):")
            for k, v in plan["env"].items():
                print(f"  {k}={v}")
            print(f"  CMD: {' '.join(plan['argv'])}")
        return 0

    state_dir.mkdir(parents=True, exist_ok=True)
    pid_file = state_dir / "server.pid"
    meta_file = state_dir / "server.json"
    stats_file = Path(plan["stats_out"])
    log_file = state_dir / "server.log"

    existing_pid, existing_meta = _read_server_state(state_dir)
    if existing_pid is not None:
        if _pid_is_alive(existing_pid):
            existing_port = existing_meta.get("port") if existing_meta else None
            raise CohercerError(
                f"llama-server is already running (PID {existing_pid}, port={existing_port}). "
                f"Run './cohercer stop' first."
            )
        pid_file.unlink(missing_ok=True)

    # Clear stale stats from previous runs so status/stop always reflect the active run.
    stats_file.unlink(missing_ok=True)

    child_env = dict(os.environ)
    child_env.update(plan["env"])

    def _write_state(proc_pid: int) -> None:
        pid_file.write_text(f"{proc_pid}\n", encoding="utf-8")
        meta_payload = {
            "pid": proc_pid,
            "mode": "daemon" if args.daemon else "foreground",
            "model": str(model_path),
            "preset": preset["name"] if preset else None,
            "profile": profile,
            "host": args.host,
            "port": args.port,
            "alias": alias,
            "ctx": ctx,
            "ngl": ngl,
            "kv_type": kv_type,
            "stats_out": str(stats_file),
            "log_file": str(log_file) if args.daemon else None,
            "cmd": plan["argv"],
            "started_at": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        }
        meta_file.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")

    if args.daemon:
        log_fh = open(log_file, "w", encoding="utf-8")
        try:
            proc = subprocess.Popen(
                plan["argv"],
                env=child_env,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fh.close()

        _write_state(proc.pid)
        health_url = f"http://{args.host}:{args.port}/health"
        deadline = time.monotonic() + float(args.startup_timeout)
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                pid_file.unlink(missing_ok=True)
                tail = _tail_file(log_file)
                raise CohercerError(
                    f"llama-server exited prematurely (rc={proc.returncode}). Log tail:\n{tail}"
                )
            code, _ = _http_get_json(health_url, timeout=1.5)
            if code == 200:
                ready = True
                break
            time.sleep(0.5)

        if not ready:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()
            pid_file.unlink(missing_ok=True)
            tail = _tail_file(log_file)
            raise CohercerError(
                f"llama-server did not become healthy within {args.startup_timeout}s. Log tail:\n{tail}"
            )

        base_url = f"http://{args.host}:{args.port}"
        if args.json:
            print(json.dumps({
                "status": "running",
                "pid": proc.pid,
                "webui_url": base_url,
                "api_url": f"{base_url}/v1",
                "log_file": str(log_file),
                "stats_out": str(stats_file),
            }, indent=2))
        else:
            print(f"Server ready (PID {proc.pid})")
            print(f"  Web UI     : {base_url}")
            print(f"  OpenAI API : {base_url}/v1")
            print(f"  Log file   : {log_file}")
            print("  Commands   : ./cohercer chat  |  ./cohercer status  |  ./cohercer stop")
        return 0

    # Foreground mode
    proc = subprocess.Popen(plan["argv"], env=child_env)
    _write_state(proc.pid)

    def _forward_sig(signum: int, _frame: Any) -> None:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)

    old_int = signal.signal(signal.SIGINT, _forward_sig)
    old_term = signal.signal(signal.SIGTERM, _forward_sig)
    try:
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGINT, old_int)
        signal.signal(signal.SIGTERM, old_term)
        pid_file.unlink(missing_ok=True)

    stats = parse_stats_json(stats_file)
    if stats:
        _print_stats_summary(stats)
    return rc


def cmd_status(args: argparse.Namespace) -> int:
    state_dir = get_state_dir()
    pid, meta = _read_server_state(state_dir)
    alive = _pid_is_alive(pid) if pid is not None else False
    if pid is not None and not alive:
        (state_dir / "server.pid").unlink(missing_ok=True)
        pid = None

    host = args.host or (meta.get("host") if meta else "127.0.0.1") or "127.0.0.1"
    port = args.port or (meta.get("port") if meta else 8080) or 8080
    base_url = f"http://{host}:{port}"

    health_code, health_body = _http_get_json(f"{base_url}/health", timeout=2.0)
    models_code, models_body = _http_get_json(f"{base_url}/v1/models", timeout=2.0)

    gpu_mem = read_gpu_memory_info()
    ram = read_proc_meminfo()
    stats_path = Path(meta["stats_out"]) if (meta and meta.get("stats_out")) else (state_dir / "stats.json")
    stats = parse_stats_json(stats_path)

    payload = {
        "schema": "cohercer/status/v1",
        "running": alive or (health_code == 200),
        "pid": pid,
        "url": base_url,
        "health_http": health_code,
        "health": health_body,
        "models_http": models_code,
        "models": models_body,
        "server_meta": meta,
        "gpu_vulkan": gpu_mem,
        "host_ram": {
            "mem_total_bytes": ram.get("MemTotal"),
            "mem_available_bytes": ram.get("MemAvailable"),
        },
        "stats": stats,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    state_str = "RUNNING" if payload["running"] else "STOPPED"
    print(f"Server Status : {state_str}" + (f" (PID {pid})" if pid else ""))
    print(f"Endpoint      : {base_url} (health HTTP {health_code if health_code is not None else 'unreachable'})")
    if meta:
        print(
            f"Config        : model={Path(meta.get('model', '')).name}, profile={meta.get('profile')}, "
            f"ngl={meta.get('ngl')}, ctx={meta.get('ctx')}, kv={meta.get('kv_type')}"
        )
    if isinstance(models_body, dict) and models_body.get("data"):
        ids = ", ".join(str(m.get("id")) for m in models_body["data"])
        print(f"Loaded Models : {ids}")
    print(
        f"Live Memory   : GTT {_fmt_gib(gpu_mem['gtt_used_bytes'])} / {_fmt_gib(gpu_mem['gtt_total_bytes'])}, "
        f"VRAM {_fmt_mib(gpu_mem['vram_used_bytes'])} / {_fmt_mib(gpu_mem['vram_total_bytes'])}, "
        f"RAM avail {_fmt_gib(ram.get('MemAvailable'))}"
    )
    if stats:
        _print_stats_summary(stats)
    else:
        print(f"NPU stats     : not flushed yet ({stats_path})")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    state_dir = get_state_dir()
    pid_file = state_dir / "server.pid"
    pid, meta = _read_server_state(state_dir)
    stats_path = Path(meta["stats_out"]) if (meta and meta.get("stats_out")) else (state_dir / "stats.json")

    if pid is None or not _pid_is_alive(pid):
        pid_file.unlink(missing_ok=True)
        print("No running cohercer llama-server found.")
        stats = parse_stats_json(stats_path)
        if stats:
            _print_stats_summary(stats)
        return 0

    print(f"Stopping llama-server (PID {pid}) with SIGTERM...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    deadline = time.monotonic() + float(args.timeout)
    while time.monotonic() < deadline:
        if not _pid_is_alive(pid):
            break
        time.sleep(0.2)

    if _pid_is_alive(pid):
        print(f"Process {pid} did not exit within {args.timeout}s; sending SIGKILL...")
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        time.sleep(0.3)

    pid_file.unlink(missing_ok=True)
    print(f"Stopped PID {pid}.")
    stats = parse_stats_json(stats_path)
    if stats:
        _print_stats_summary(stats)
    else:
        print(f"No stats file written at {stats_path}.")
    return 0


# ---------------------------------------------------------------------------
# Subcommand: chat
# ---------------------------------------------------------------------------
def _discover_chat_model(base_url: str) -> str:
    code, body = _http_get_json(f"{base_url}/v1/models", timeout=3.0)
    if code == 200 and isinstance(body, dict) and body.get("data"):
        model_id = body["data"][0].get("id")
        if model_id:
            return str(model_id)
    return "default"


def _post_chat(base_url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as err:
        try:
            err_body = err.read().decode("utf-8", errors="replace") if err.fp else ""
        finally:
            err.close()
        raise CohercerError(f"HTTP {err.code} from {base_url}/v1/chat/completions: {err_body}") from err
    except (urllib.error.URLError, OSError, TimeoutError) as err:
        raise CohercerError(f"Failed to connect to {base_url}/v1/chat/completions: {err}") from err


def _format_chat_timing(resp: dict[str, Any]) -> str:
    parts: list[str] = []
    timings = resp.get("timings")
    if isinstance(timings, dict):
        if timings.get("prompt_per_second") is not None:
            parts.append(f"pp={float(timings['prompt_per_second']):.2f} t/s")
        if timings.get("predicted_per_second") is not None:
            parts.append(f"tg={float(timings['predicted_per_second']):.2f} t/s")
    usage = resp.get("usage")
    if isinstance(usage, dict):
        pt = usage.get("prompt_tokens")
        ct = usage.get("completion_tokens")
        if pt is not None or ct is not None:
            parts.append(f"tokens={pt}/{ct}")
    return f"[{' | '.join(parts)}]" if parts else ""


def cmd_chat(args: argparse.Namespace) -> int:
    base_url = f"http://{args.host}:{args.port}"
    model = args.model or _discover_chat_model(base_url)

    messages: list[dict[str, str]] = []
    if args.system:
        messages.append({"role": "system", "content": args.system})

    if args.message is not None:
        messages.append({"role": "user", "content": args.message})
        payload = build_chat_payload(
            model=model,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            no_think=args.no_think,
        )
        resp = _post_chat(base_url, payload)
        if args.json:
            print(json.dumps(resp, indent=2))
            return 0
        choice = (resp.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "").strip()
        print(content)
        timing_str = _format_chat_timing(resp)
        if timing_str:
            print(timing_str, file=sys.stderr)
        return 0

    # Interactive multi-turn REPL
    print(f"cohercer chat REPL connected to {base_url} (model={model})")
    print("Commands: /clear (reset history), /stats (last turn & NPU telemetry), quit/exit")
    last_resp: dict[str, Any] | None = None
    state_dir = get_state_dir()

    while True:
        try:
            user_input = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("")
            break
        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            break
        if user_input == "/clear":
            messages = [{"role": "system", "content": args.system}] if args.system else []
            print("Conversation cleared.")
            continue
        if user_input == "/stats":
            if last_resp:
                print(_format_chat_timing(last_resp) or "No timing data in last response.")
            stats = parse_stats_json(state_dir / "stats.json")
            if stats:
                _print_stats_summary(stats)
            continue

        messages.append({"role": "user", "content": user_input})
        payload = build_chat_payload(
            model=model,
            messages=messages,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            no_think=args.no_think,
        )
        try:
            resp = _post_chat(base_url, payload)
        except CohercerError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            messages.pop()
            continue

        last_resp = resp
        choice = (resp.get("choices") or [{}])[0]
        content = ((choice.get("message") or {}).get("content") or "").strip()
        messages.append({"role": "assistant", "content": content})
        print(f"\n{content}")
        timing_str = _format_chat_timing(resp)
        if timing_str:
            print(timing_str)

    return 0


# ---------------------------------------------------------------------------
# Subcommand: harness (OpenCode integration)
# ---------------------------------------------------------------------------
def _discover_opencode_binary() -> Path | None:
    which_hit = shutil.which("opencode")
    if which_hit:
        return Path(which_hit)
    local_bin = Path.home() / ".opencode" / "bin" / "opencode"
    if local_bin.is_file():
        return local_bin
    return None


def cmd_harness_opencode(args: argparse.Namespace) -> int:
    provider_cfg = build_opencode_provider_config(
        host=args.host,
        port=args.port,
        ctx_27b=args.ctx,
        ctx_9b=args.ctx_9b,
    )

    if not args.write:
        snippet = {
            "$schema": "https://opencode.ai/config.json",
            "provider": {"cohercer": provider_cfg},
        }
        if args.set_default:
            snippet["model"] = (
                args.set_default
                if "/" in args.set_default
                else f"cohercer/{args.set_default}"
            )
        print(json.dumps(snippet, indent=2))
        print("\nRun with --write to merge into OpenCode config, then launch:")
        print("  opencode -m cohercer/qwen3.8-27b")
        return 0

    cfg_path = (
        Path(args.config_path).expanduser()
        if args.config_path
        else (Path.home() / ".config" / "opencode" / "opencode.jsonc")
    )
    written = write_opencode_config(
        cfg_path,
        provider_cfg,
        set_default_model=args.set_default,
    )
    print(f"Updated OpenCode config: {written}")
    print(f"  Endpoint : {provider_cfg['options']['baseURL']}")
    print(f"  Models   : cohercer/qwen3.8-27b (ctx={args.ctx}), cohercer/qwen3.5-9b (ctx={args.ctx_9b})")

    if not args.no_reload:
        opencode_bin = _discover_opencode_binary()
        if opencode_bin is not None:
            proc = subprocess.run(
                [str(opencode_bin), "reload"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            if proc.returncode == 0:
                print("Reloaded OpenCode background configuration.")
            else:
                print("Note: OpenCode background service reload returned non-zero (run cleanly when ready).")

    print("Launch OpenCode with: opencode -m cohercer/qwen3.8-27b")
    return 0


# ---------------------------------------------------------------------------
# Argument Parser & Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cohercer",
        description="Portable CLI launcher for NPU_GPU_cohercer (AMD XDNA 2 NPU + Vulkan iGPU).",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {COHERCER_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check kernel, /dev/accel/accel0, xrt-smi, GTT/UMA, binaries, and profiles.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_doc.set_defaults(func=cmd_doctor)

    p_inst = sub.add_parser("install", help="Build libggml-xdna.so, run CTest, and optionally setup IRON/profiles.")
    p_inst.add_argument("--llama-dir", help="Path to llama.cpp checkout.")
    p_inst.add_argument("--build-dir", help="CMake build directory (default: ggml-xdna/build).")
    p_inst.add_argument("--setup-iron", action="store_true", help="Run scripts/setup_ironenv.sh --install --yes.")
    p_inst.add_argument("--build-profile", help="Compile T1 profile by name or GGUF path.")
    p_inst.add_argument("--skip-tests", action="store_true", help="Skip running ctest after build.")
    p_inst.add_argument("--dry-run", action="store_true", help="Print planned commands without modifying anything.")
    p_inst.set_defaults(func=cmd_install)

    p_ctx = sub.add_parser("ctx-budget", help="Compute exact GTT/UMA memory budgets and context tiers from GGUF header.")
    p_ctx.add_argument("--model", required=True, help="GGUF file path or preset alias (27b, 9b).")
    p_ctx.add_argument("--ngl", type=int, default=None, help="GPU offload layers (defaults to preset or block_count).")
    p_ctx.add_argument("--kv-type", choices=("q8_0", "f16", "q4_0", "all"), default="all", help="KV cache quantization type.")
    p_ctx.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ctx.set_defaults(func=cmd_ctx_budget)

    p_srv = sub.add_parser("serve", help="Launch unmodified llama-server with Vulkan0 + XDNA0 Mode 2a NPU offload.")
    p_srv.add_argument("--preset", choices=("auto", *PRESETS), help="Built-in model preset (auto, 27b, 9b; default: auto when --model is omitted).")
    p_srv.add_argument("--model", help="Explicit path to GGUF model file.")
    p_srv.add_argument("--profile", help="GGML_XDNA_PROFILE override (default: preset profile or auto).")
    p_srv.add_argument("--ngl", type=int, help="GPU offload layers.")
    p_srv.add_argument("--ctx", type=int, help="Context size.")
    p_srv.add_argument("--kv-type", choices=("q8_0", "f16", "q4_0"), help="KV cache data type for K/V.")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080).")
    p_srv.add_argument("--alias", help="OpenAI API model alias.")
    p_srv.add_argument("--reasoning", choices=("auto", "on", "off"), help="Reasoning mode passed to llama-server.")
    p_srv.add_argument(
        "--reasoning-format",
        choices=("deepseek", "none", "deepseek-legacy"),
        default="deepseek",
        help="Reasoning extraction format passed to llama-server (default: deepseek).",
    )
    p_srv.add_argument("--ubatch", type=int, default=512, help="Physical micro-batch size (default: 512).")
    p_srv.add_argument("--batch", type=int, default=2048, help="Logical batch size (default: 2048).")
    p_srv.add_argument("--parallel", type=int, default=1, help="Number of decoding slots (default: 1).")
    p_srv.add_argument("--no-webui", action="store_true", help="Disable llama-server Web UI.")
    p_srv.add_argument("--daemon", action="store_true", help="Run in background and wait for /health readiness.")
    p_srv.add_argument("--startup-timeout", type=int, default=180, help="Daemon health wait timeout in seconds.")
    p_srv.add_argument("--force", action="store_true", default=False, help="Override live MemAvailable and GTT OOM preflight checks.")
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved env and command without launching.")
    p_srv.add_argument("--json", action="store_true", help="Emit JSON output (for --dry-run / --daemon).")
    p_srv.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-server (repeatable).")
    p_srv.set_defaults(func=cmd_serve)

    p_har = sub.add_parser("harness", help="Configure open-source CLI/coding agent harnesses for cohercer.")
    har_sub = p_har.add_subparsers(dest="harness_target", required=True)
    p_oc = har_sub.add_parser("opencode", help="Configure OpenCode provider 'cohercer' for local NPU+iGPU serving.")
    p_oc.add_argument("--host", default="127.0.0.1", help="cohercer server host (default: 127.0.0.1).")
    p_oc.add_argument("--port", type=int, default=8080, help="cohercer server port (default: 8080).")
    p_oc.add_argument("--ctx", type=int, default=32768, help="Context limit declared for cohercer/qwen3.8-27b (default: 32768).")
    p_oc.add_argument("--ctx-9b", type=int, default=32768, help="Context limit declared for cohercer/qwen3.5-9b (default: 32768).")
    p_oc.add_argument("--write", action="store_true", help="Merge into ~/.config/opencode/opencode.jsonc (or --config-path).")
    p_oc.add_argument(
        "--set-default",
        choices=("qwen3.8-27b", "qwen3.5-9b", "cohercer/qwen3.8-27b", "cohercer/qwen3.5-9b"),
        default=None,
        help="Optionally set default top-level OpenCode model when writing config.",
    )
    p_oc.add_argument("--config-path", default=None, help="Explicit OpenCode config file path override.")
    p_oc.add_argument("--no-reload", action="store_true", help="Skip calling 'opencode reload' after writing.")
    p_oc.set_defaults(func=cmd_harness_opencode)

    p_st = sub.add_parser("status", help="Inspect running llama-server health, memory usage, and NPU telemetry.")
    p_st.add_argument("--host", default=None, help="Server host (default: tracked state or 127.0.0.1).")
    p_st.add_argument("--port", type=int, default=None, help="Server port (default: tracked state or 8080).")
    p_st.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_st.set_defaults(func=cmd_status)

    p_stop = sub.add_parser("stop", help="Gracefully stop tracked llama-server and print flushed NPU telemetry.")
    p_stop.add_argument("--timeout", type=int, default=15, help="Seconds to wait after SIGTERM before SIGKILL.")
    p_stop.set_defaults(func=cmd_stop)

    p_chat = sub.add_parser("chat", help="OpenAI /v1/chat/completions client (single-shot or REPL).")
    p_chat.add_argument("--host", default="127.0.0.1", help="Server host (default: 127.0.0.1).")
    p_chat.add_argument("--port", type=int, default=8080, help="Server port (default: 8080).")
    p_chat.add_argument("--model", default=None, help="Model alias/ID (auto-discovered from /v1/models if omitted).")
    p_chat.add_argument("--system", default=None, help="Optional system prompt.")
    p_chat.add_argument("--message", default=None, help="Single-shot user prompt (omit for interactive REPL).")
    p_chat.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens (default: 1024).")
    p_chat.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature (default: 0.7).")
    p_chat.add_argument("--no-think", action="store_true", help="Set chat_template_kwargs.enable_thinking=false.")
    p_chat.add_argument("--json", action="store_true", help="Emit raw JSON response in single-shot mode.")
    p_chat.set_defaults(func=cmd_chat)

    return parser


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    passthrough: list[str] = []
    if "--" in raw_argv:
        split_idx = raw_argv.index("--")
        passthrough = raw_argv[split_idx + 1 :]
        raw_argv = raw_argv[:split_idx]

    parser = build_parser()
    args = parser.parse_args(raw_argv)
    if passthrough:
        if hasattr(args, "extra_arg"):
            args.extra_arg.extend(passthrough)
        else:
            parser.error(f"Unrecognized trailing arguments: {' '.join(passthrough)}")

    try:
        return int(args.func(args))
    except CohercerError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
