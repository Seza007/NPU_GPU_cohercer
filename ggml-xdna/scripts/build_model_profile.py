#!/usr/bin/env python3
"""Model-Targeted T1 Profile Compiler & GGUF Inspector for ggml-xdna.

Builds precompiled IRON T1 kernel bundles (<dtype>_m<M>_n<N>_k<K>[_fm].{xclbin,insts.bin})
into ~/.cache/ggml-xdna/profiles/<profile>/ (or --out-dir), matching the exact
runtime contract in src/xdna-config.h and src/xdna-exec.cpp.

Supports:
  - Built-in named profiles: qwen25-1.5b, qwen38-27b, qwen35-9b, inkling2-mini
  - Pure-Python GGUF v2/v3 header-only tensor shape discovery (--gguf <path>)
  - Planning & validation without invoking aiecc (--dry-run, --list-profiles)
  - Manifest generation with sha256 digests (--write-manifest)
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SCHEMA_PLAN = "ggml-xdna/profile-plan/v1"
SCHEMA_MANIFEST = "ggml-xdna/profile-manifest/v1"
SCHEMA_PROFILES = "ggml-xdna/profile-list/v1"

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
IRON_DIR = REPO_ROOT / "kernels" / "iron"
COMPILE_KERNELS_SH = REPO_ROOT / "kernels" / "compile_kernels.sh"

DEFAULT_IRONENV = Path(os.environ.get("GGML_XDNA_IRONENV") or (Path.home() / ".local/share/ggml-xdna/ironenv"))
DEFAULT_CACHE_DIR = Path(os.environ.get("GGML_XDNA_CACHE_DIR") or (Path.home() / ".cache/ggml-xdna"))
DEFAULT_KOBJ_DIR = Path(
    os.environ.get("GGML_XDNA_KOBJ_DIR")
    or (Path(os.environ.get("GGML_XDNA_KERNEL_CACHE") or (Path.home() / ".cache/ggml-xdna/kernels")) / "build")
)

ALLOWED_M_TILES = (1024, 512, 256, 128, 64, 32)
SUPPORTED_T1_DTYPES = ("q4k", "q5k", "q6k", "bf16", "f16")
FAST_MATH_CAPABLE_DTYPES = frozenset(("q4k", "bf16", "f16"))

IRON_DTYPE_ARG = {
    "q4k": "q4_k",
    "q5k": "q5_k",
    "q6k": "q6_k",
    "bf16": "bf16",
    "f16": "f16",
}

# GGML tensor type IDs from ggml.h (used by GGUF v2/v3 tensor headers)
GGML_TYPE_MAP: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "q4_0",
    3: "q4_1",
    6: "q5_0",
    7: "q5_1",
    8: "q8_0",
    9: "q8_1",
    10: "q2_k",
    11: "q3_k",
    12: "q4k",
    13: "q5k",
    14: "q6k",
    15: "q8_k",
    16: "iq2_xxs",
    17: "iq2_xs",
    18: "iq3_xxs",
    19: "iq1_s",
    20: "iq4_nl",
    21: "iq3_s",
    22: "iq2_s",
    23: "iq4_xs",
    24: "i8",
    25: "i16",
    26: "i32",
    27: "i64",
    28: "f64",
    29: "iq1_m",
    30: "bf16",
}


@dataclasses.dataclass(frozen=True)
class ProfileShape:
    dtype: str
    N: int
    K: int
    n_core: int = 32
    count: int = 1
    fast_math: bool | None = None
    note: str = ""

    @property
    def flops_weight(self) -> int:
        return self.count * self.N * self.K


@dataclasses.dataclass(frozen=True)
class NamedProfile:
    name: str
    description: str
    architecture: str
    shapes: tuple[ProfileShape, ...]
    default_m_tiles: tuple[int, ...] = (512, 256)
    notes: tuple[str, ...] = ()


# Verified from ~/models/qwen2.5-1.5b-instruct-q4_k_m.gguf (28 layers, qwen2)
QWEN25_1_5B_SHAPES = (
    ProfileShape("q4k", 8960, 1536, n_core=32, count=56, note="ffn_gate/up"),
    ProfileShape("q6k", 1536, 8960, n_core=16, count=14, note="ffn_down (q6_k)"),
    ProfileShape("q4k", 1536, 8960, n_core=32, count=14, note="ffn_down (q4_k)"),
    ProfileShape("q4k", 1536, 1536, n_core=32, count=56, note="attn_q/output"),
    ProfileShape("q4k", 256, 1536, n_core=32, count=42, note="attn_k/v (q4_k)"),
    ProfileShape("q6k", 256, 1536, n_core=16, count=14, note="attn_k/v (q6_k)"),
)

# Verified from ~/models/Huihui-Qwen3.8-27B-abliterated-Q4_K.gguf (64 layers, qwen35)
QWEN38_27B_SHAPES = (
    ProfileShape("q4k", 17408, 5120, n_core=32, count=130, note="ffn_gate/up"),
    ProfileShape("q6k", 5120, 17408, n_core=16, count=33, note="ffn_down (q6_k)"),
    ProfileShape("q4k", 5120, 17408, n_core=32, count=32, note="ffn_down (q4_k)"),
    ProfileShape("q4k", 5120, 6144, n_core=32, count=65, note="attn/ssm_out (6144->5120)"),
    ProfileShape("q4k", 6144, 5120, n_core=32, count=48, note="attn_q/ssm_in (5120->6144)"),
    ProfileShape("q6k", 10240, 5120, n_core=16, count=24, note="ssm_qkv (q6_k)"),
    ProfileShape("q4k", 10240, 5120, n_core=32, count=24, note="ssm_qkv (q4_k)"),
    ProfileShape("q4k", 12288, 5120, n_core=32, count=17, note="attn_qkv/gate"),
    ProfileShape("q4k", 1024, 5120, n_core=32, count=25, note="attn_kv (q4_k)"),
    ProfileShape("q6k", 1024, 5120, n_core=16, count=9, note="attn_kv (q6_k)"),
)

# Verified from ~/models/Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf (32 layers, qwen35)
QWEN35_9B_SHAPES = (
    ProfileShape("q4k", 12288, 4096, n_core=32, count=64, note="ffn_gate/up"),
    ProfileShape("q4k", 4096, 4096, n_core=32, count=56, note="attn_gate/q/output"),
    ProfileShape("q4k", 4096, 12288, n_core=32, count=16, note="ffn_down (q4_k)"),
    ProfileShape("q5k", 8192, 4096, n_core=32, count=24, note="ssm_qkv (q5_k)"),
    ProfileShape("q6k", 4096, 12288, n_core=16, count=16, note="ffn_down (q6_k)"),
    ProfileShape("q4k", 8192, 4096, n_core=32, count=8, note="attn_q (q4_k)"),
    ProfileShape("q4k", 1024, 4096, n_core=32, count=11, note="attn_k/v (q4_k)"),
    ProfileShape("q6k", 1024, 4096, n_core=16, count=5, note="attn_k/v (q6_k)"),
)

# Inkling-2-Mini placeholder profile (ready for future llama.cpp inkling2_loop support)
INKLING2_MINI_SHAPES = (
    ProfileShape("q4k", 5632, 2048, n_core=32, count=32, note="loop_ffn_gate/up"),
    ProfileShape("q4k", 2048, 5632, n_core=32, count=16, note="loop_ffn_down"),
    ProfileShape("q4k", 2048, 2048, n_core=32, count=32, note="loop_attn_q/o"),
    ProfileShape("q4k", 512, 2048, n_core=32, count=16, note="loop_attn_k/v"),
)

BUILTIN_PROFILES: dict[str, NamedProfile] = {
    "qwen25-1.5b": NamedProfile(
        name="qwen25-1.5b",
        description="Qwen2.5-1.5B-Instruct Q4_K_M (28 layers, verified GGUF shapes)",
        architecture="qwen2",
        shapes=QWEN25_1_5B_SHAPES,
        notes=("All 6 blk.* tensor shapes are exact multiples of 256.",),
    ),
    "qwen38-27b": NamedProfile(
        name="qwen38-27b",
        description="Huihui-Qwen3.8-27B-abliterated Q4_K (64 layers, verified GGUF shapes)",
        architecture="qwen35",
        shapes=QWEN38_27B_SHAPES,
        notes=(
            "q6k shapes compile with n_core=16 (N_macro=128) to fit 52 KB L1 budget.",
            "Small SSM projections (e.g. N=48) automatically fall back to CPU.",
        ),
    ),
    "qwen35-9b": NamedProfile(
        name="qwen35-9b",
        description="Qwen3.5-9B Q4_K_M hybrid Gated-DeltaNet/Attention (use --gguf for exact model mix)",
        architecture="qwen35",
        shapes=QWEN35_9B_SHAPES,
        notes=("Pass --gguf <path> to extract exact tensor dtypes/dimensions from a local GGUF.",),
    ),
    "inkling2-mini": NamedProfile(
        name="inkling2-mini",
        description="Inkling-2-Mini profile (ready for future llama.cpp inkling2_loop support)",
        architecture="inkling2_loop",
        shapes=INKLING2_MINI_SHAPES,
        notes=("Placeholder dimensions aligned to 256; update via --gguf once inkling2_loop GGUFs ship.",),
    ),
}


# ---------------------------------------------------------------------------
# Pure-Python GGUF v2/v3 Header-Only Parser
# ---------------------------------------------------------------------------
_GGUF_SCALAR_SIZES = {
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

_GGUF_SCALAR_FMT = {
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

_WANTED_METADATA_KEYS = frozenset({
    "general.architecture",
    "general.name",
    "general.quantization_version",
    "general.file_type",
})


class GgufParseError(ValueError):
    """Raised when a file is not a valid GGUF v2/v3 header."""


def _read_exact(fh, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise GgufParseError(f"unexpected EOF reading GGUF header (wanted {n} B, got {len(buf)} B)")
    return buf


def _read_gguf_str(fh) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 16 * 1024 * 1024:
        raise GgufParseError(f"implausible GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_or_read_gguf_val(fh, vtype: int, keep: bool) -> Any:
    if vtype in _GGUF_SCALAR_SIZES:
        raw = _read_exact(fh, _GGUF_SCALAR_SIZES[vtype])
        return struct.unpack(_GGUF_SCALAR_FMT[vtype], raw)[0] if keep else None
    if vtype == 8:
        return _read_gguf_str(fh) if keep else _skip_gguf_str(fh)
    if vtype == 9:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if count > 64 * 1024 * 1024:
            raise GgufParseError(f"implausible GGUF array length: {count}")
        if elem_type in _GGUF_SCALAR_SIZES and not keep:
            fh.seek(count * _GGUF_SCALAR_SIZES[elem_type], os.SEEK_CUR)
            return None
        vals = [] if keep else None
        for _ in range(count):
            v = _skip_or_read_gguf_val(fh, elem_type, keep)
            if keep:
                vals.append(v)
        return vals
    raise GgufParseError(f"unsupported GGUF metadata value type: {vtype}")


def _skip_gguf_str(fh) -> None:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 16 * 1024 * 1024:
        raise GgufParseError(f"implausible GGUF string length: {length}")
    fh.seek(length, os.SEEK_CUR)


def parse_gguf_header(path: str | Path) -> dict[str, Any]:
    """Reads only the GGUF v2/v3 metadata & tensor info table (never loads weights)."""
    p = Path(path)
    with open(p, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise GgufParseError(f"{p}: bad magic {magic!r} (expected b'GGUF')")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise GgufParseError(f"{p}: unsupported GGUF version {version} (expected 2 or 3)")

        metadata: dict[str, Any] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            keep = (
                key in _WANTED_METADATA_KEYS
                or key.endswith(".block_count")
                or key.endswith(".embedding_length")
                or key.endswith(".feed_forward_length")
                or key.endswith(".head_count")
                or key.endswith(".head_count_kv")
            )
            val = _skip_or_read_gguf_val(fh, vtype, keep=keep)
            if keep:
                metadata[key] = val

        tensors: list[dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fh)
            (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
            if n_dims > 8:
                raise GgufParseError(f"{p}: tensor {name!r} has implausible n_dims={n_dims}")
            dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)))
            ggml_type_id, offset = struct.unpack("<IQ", _read_exact(fh, 12))
            dtype_name = GGML_TYPE_MAP.get(ggml_type_id, f"type_{ggml_type_id}")
            tensors.append({
                "name": name,
                "n_dims": n_dims,
                "dims": dims,
                "ggml_type_id": ggml_type_id,
                "dtype": dtype_name,
                "offset": offset,
            })

    return {
        "path": str(p),
        "file_size_bytes": p.stat().st_size,
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "metadata": metadata,
        "tensors": tensors,
    }


def is_shape_npu_compatible(dtype: str, N: int, K: int, cols: int = 8) -> tuple[bool, int, str]:
    """Returns (compatible, recommended_n_core, reason)."""
    if dtype not in SUPPORTED_T1_DTYPES:
        return False, 0, f"dtype {dtype!r} not in {SUPPORTED_T1_DTYPES}"
    if K <= 0 or K % 256 != 0:
        return False, 0, f"K={K} not divisible by 256"
    if dtype == "q6k":
        n_macro = cols * 16  # 128 on 8 cols
        if N <= 0 or N % n_macro != 0:
            return False, 0, f"N={N} not divisible by {n_macro} (q6k n_core=16, cols={cols})"
        return True, 16, ""
    n_macro = cols * 32  # 256 on 8 cols
    if N <= 0 or N % n_macro != 0:
        return False, 0, f"N={N} not divisible by {n_macro} ({dtype} n_core=32, cols={cols})"
    return True, 32, ""


def discover_gguf_shapes(
    gguf_path: str | Path,
    cols: int = 8,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Inspects 2D blk.* tensors in a GGUF header and ranks compatible NPU shapes."""
    header = parse_gguf_header(gguf_path)
    counts: dict[tuple[str, int, int], int] = defaultdict(int)
    examples: dict[tuple[str, int, int], str] = {}

    for t in header["tensors"]:
        if t["n_dims"] != 2 or not t["name"].startswith("blk."):
            continue
        # GGUF ne[0]=K (row length), ne[1]=N (output rows)
        K, N = int(t["dims"][0]), int(t["dims"][1])
        key = (t["dtype"], N, K)
        counts[key] += 1
        examples.setdefault(key, t["name"])

    compatible: list[ProfileShape] = []
    incompatible: list[dict[str, Any]] = []

    for (dtype, N, K), cnt in counts.items():
        ok, n_core, reason = is_shape_npu_compatible(dtype, N, K, cols=cols)
        if ok:
            compatible.append(
                ProfileShape(
                    dtype=dtype,
                    N=N,
                    K=K,
                    n_core=n_core,
                    count=cnt,
                    note=f"eg:{examples[(dtype, N, K)]}",
                )
            )
        else:
            incompatible.append({
                "dtype": dtype,
                "N": N,
                "K": K,
                "count": cnt,
                "flops_weight": cnt * N * K,
                "reason": reason,
                "example_tensor": examples[(dtype, N, K)],
            })

    compatible.sort(key=lambda s: (-s.flops_weight, s.dtype, -s.N, -s.K))
    incompatible.sort(key=lambda d: (-d["flops_weight"], d["dtype"], d["N"], d["K"]))

    total_compat_flops = sum(s.flops_weight for s in compatible)
    total_all_flops = total_compat_flops + sum(d["flops_weight"] for d in incompatible)

    if top_k is not None and top_k > 0:
        selected = compatible[:top_k]
        dropped_top_k = compatible[top_k:]
    else:
        selected = compatible
        dropped_top_k = []

    return {
        "gguf_path": header["path"],
        "gguf_version": header["version"],
        "file_size_bytes": header["file_size_bytes"],
        "metadata": header["metadata"],
        "n_tensors": header["n_tensors"],
        "compatible_shapes": selected,
        "dropped_by_top_k": dropped_top_k,
        "incompatible_shapes": incompatible,
        "flops_coverage_ratio": (
            round(sum(s.flops_weight for s in selected) / total_all_flops, 6)
            if total_all_flops > 0
            else 0.0
        ),
    }


# ---------------------------------------------------------------------------
# Compilation Planning & Execution
# ---------------------------------------------------------------------------
def sanitize_profile_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip()).strip("-.").lower()
    return cleaned or "custom"


def _parse_m_tiles(raw: str) -> list[int]:
    tiles: list[int] = []
    for part in (raw or "").split(","):
        part = part.strip()
        if not part:
            continue
        val = int(part)
        if val not in ALLOWED_M_TILES:
            raise ValueError(f"M_tile={val} not in C++ XDNA_T1_M_TILES {ALLOWED_M_TILES}")
        if val not in tiles:
            tiles.append(val)
    if not tiles:
        raise ValueError("at least one M tile is required")
    return tiles


def resolve_fast_math(dtype: str, mode: str, shape_override: bool | None = None) -> bool:
    can_fm = dtype in FAST_MATH_CAPABLE_DTYPES
    if not can_fm:
        return False
    if mode == "exact":
        return False
    if mode == "fast":
        return True
    if shape_override is not None:
        return bool(shape_override)
    return True  # auto: fast-math for q4k/bf16/f16, exact for q6k/q5k


def format_bundle_stem(dtype: str, m_tile: int, N: int, K: int, fast_math: bool) -> str:
    suffix = "_fm" if (fast_math and dtype in FAST_MATH_CAPABLE_DTYPES) else ""
    return f"{dtype}_m{m_tile}_n{N}_k{K}{suffix}"


def select_m_core(m_tile: int, cols: int) -> tuple[int | None, str]:
    """Chooses valid m_core for (m_tile, cols) matching IRON validate()."""
    if m_tile < 128 or m_tile % 128 != 0:
        return None, (
            f"M_tile={m_tile} cannot be compiled by current IRON generators "
            "(m_macro = 4 * m_core >= 128)"
        )
    if cols == 4:
        return 32, ""
    if m_tile % 256 == 0:
        return 64, ""
    return 32, ""


def build_compile_plan(
    profile_name: str,
    shapes: list[ProfileShape],
    m_tiles: list[int],
    cols: int,
    fast_math_mode: str,
    out_dir: Path,
    skip_existing: bool,
    ironenv: Path,
    kobj_dir: Path,
    gguf_info: dict[str, Any] | None = None,
    profile_notes: tuple[str, ...] = (),
) -> dict[str, Any]:
    iron_py = ironenv / "bin" / "python"
    items: list[dict[str, Any]] = []
    warnings: list[str] = list(profile_notes)
    seen_stems: set[str] = set()

    for m_tile in m_tiles:
        m_core, m_err = select_m_core(m_tile, cols)
        if m_core is None:
            warnings.append(m_err)
            continue
        for shape in shapes:
            ok, rec_n_core, shape_err = is_shape_npu_compatible(
                shape.dtype, shape.N, shape.K, cols=cols
            )
            if not ok:
                warnings.append(f"skipping {shape.dtype} N={shape.N} K={shape.K}: {shape_err}")
                continue
            n_core = rec_n_core if shape.dtype == "q6k" and m_core == 64 else (shape.n_core or rec_n_core)
            if shape.dtype != "q6k":
                n_core = 32
            elif n_core not in (16, 32):
                n_core = 16

            eff_fm = resolve_fast_math(shape.dtype, fast_math_mode, shape.fast_math)
            stem = format_bundle_stem(shape.dtype, m_tile, shape.N, shape.K, eff_fm)
            if stem in seen_stems:
                continue
            seen_stems.add(stem)

            xclbin_path = out_dir / f"{stem}.xclbin"
            insts_path = out_dir / f"{stem}.insts.bin"
            exists = xclbin_path.is_file() and xclbin_path.stat().st_size > 0 and insts_path.is_file() and insts_path.stat().st_size > 0

            if shape.dtype in ("bf16", "f16"):
                generator = IRON_DIR / "xgemm_bf16.py"
                cmd = [
                    str(iron_py),
                    str(generator),
                    "--dtype", IRON_DTYPE_ARG[shape.dtype],
                    "--M", str(m_tile),
                    "--N", str(shape.N),
                    "--K", str(shape.K),
                    "--cols", str(cols),
                    "--m-core", str(m_core),
                ]
            else:
                generator = IRON_DIR / "xgemm_q4k_q6k.py"
                cmd = [
                    str(iron_py),
                    str(generator),
                    "--dtype", IRON_DTYPE_ARG[shape.dtype],
                    "--M", str(m_tile),
                    "--N", str(shape.N),
                    "--K", str(shape.K),
                    "--cols", str(cols),
                    "--m-core", str(m_core),
                    "--n-core", str(n_core),
                ]

            if eff_fm:
                cmd.append("--fast-math")
            cmd.extend(["--xclbin-path", str(xclbin_path), "--insts-path", str(insts_path)])

            items.append({
                "stem": stem,
                "dtype": shape.dtype,
                "iron_dtype": IRON_DTYPE_ARG[shape.dtype],
                "m_tile": m_tile,
                "N": shape.N,
                "K": shape.K,
                "cols": cols,
                "m_core": m_core,
                "n_core": n_core if shape.dtype not in ("bf16", "f16") else 32,
                "fast_math": eff_fm,
                "count": shape.count,
                "flops_weight": shape.flops_weight,
                "note": shape.note,
                "generator": str(generator),
                "xclbin_path": str(xclbin_path),
                "insts_path": str(insts_path),
                "already_exists": exists,
                "action": "skip" if (skip_existing and exists) else "compile",
                "argv": cmd,
            })

    if not iron_py.is_file():
        warnings.append(f"ironenv python not found: {iron_py} (compile will require setup_ironenv.sh)")

    compile_count = sum(1 for it in items if it["action"] == "compile")
    skip_count = sum(1 for it in items if it["action"] == "skip")

    plan: dict[str, Any] = {
        "schema": SCHEMA_PLAN,
        "dry_run": True,
        "profile": profile_name,
        "out_dir": str(out_dir),
        "fast_math_mode": fast_math_mode,
        "m_tiles": m_tiles,
        "cols": cols,
        "skip_existing": skip_existing,
        "ironenv": str(ironenv),
        "kobj_dir": str(kobj_dir),
        "summary": {
            "total_bundles": len(items),
            "to_compile": compile_count,
            "to_skip": skip_count,
            "unique_shapes": len({(it["dtype"], it["N"], it["K"]) for it in items}),
        },
        "bundles": items,
        "warnings": warnings,
    }
    if gguf_info is not None:
        plan["gguf"] = {
            "path": gguf_info["gguf_path"],
            "version": gguf_info["gguf_version"],
            "file_size_bytes": gguf_info["file_size_bytes"],
            "architecture": gguf_info["metadata"].get("general.architecture"),
            "name": gguf_info["metadata"].get("general.name"),
            "n_tensors": gguf_info["n_tensors"],
            "flops_coverage_ratio": gguf_info["flops_coverage_ratio"],
            "incompatible_shapes": gguf_info["incompatible_shapes"],
        }
    return plan


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ensure_kobjs(kobj_dir: Path, dtypes: set[str], ironenv: Path) -> None:
    needed = {"mm_bf16.o"}
    if "q4k" in dtypes:
        needed.add("deq_q4k.o")
    if "q5k" in dtypes:
        needed.add("deq_q5k.o")
    if "q6k" in dtypes:
        needed.add("deq_q6k.o")

    missing = [name for name in sorted(needed) if not (kobj_dir / name).is_file()]
    if not missing:
        return

    if not COMPILE_KERNELS_SH.is_file():
        raise RuntimeError(f"missing kernel objects {missing} in {kobj_dir} and {COMPILE_KERNELS_SH} not found")

    env = dict(os.environ)
    env["GGML_XDNA_IRONENV"] = str(ironenv)
    env["GGML_XDNA_KERNEL_CACHE"] = str(kobj_dir.parent)
    proc = subprocess.run(
        ["bash", str(COMPILE_KERNELS_SH), "--dtype", "objs", "--out-dir", str(kobj_dir.parent)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"compile_kernels.sh --dtype objs failed (rc={proc.returncode}):\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def _cleanup_prj_dirs(out_dir: Path, stem: str, work_dir: Path | None = None) -> None:
    if os.environ.get("GGML_XDNA_KEEP_PRJ") == "1":
        return
    candidates = [out_dir / f"{stem}.prj"]
    for base in (out_dir, work_dir):
        if base and base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and child.name.endswith(".prj"):
                    candidates.append(child)
    for prj in candidates:
        if prj.exists():
            shutil.rmtree(prj, ignore_errors=True)


def execute_compile_plan(
    plan: dict[str, Any],
    write_manifest: bool = False,
) -> dict[str, Any]:
    out_dir = Path(plan["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ironenv = Path(plan["ironenv"])
    kobj_dir = Path(plan["kobj_dir"])

    to_compile = [b for b in plan["bundles"] if b["action"] == "compile"]
    if to_compile:
        iron_py = ironenv / "bin" / "python"
        if not iron_py.is_file():
            raise RuntimeError(
                f"ironenv python not found at {iron_py}; run scripts/setup_ironenv.sh --install --yes"
            )
        _ensure_kobjs(kobj_dir, {b["dtype"] for b in to_compile}, ironenv)

    env = dict(os.environ)
    env["PATH"] = f"{ironenv / 'bin'}:{env.get('PATH', '')}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["GGML_XDNA_KOBJ_DIR"] = str(kobj_dir)
    env.setdefault("NPU_CACHE_HOME", str(kobj_dir / "npu_cache"))

    results: list[dict[str, Any]] = []
    compiled_ok = 0
    skipped = 0
    failed = 0

    for item in plan["bundles"]:
        xclbin_path = Path(item["xclbin_path"])
        insts_path = Path(item["insts_path"])
        entry: dict[str, Any] = {
            "stem": item["stem"],
            "dtype": item["dtype"],
            "m_tile": item["m_tile"],
            "N": item["N"],
            "K": item["K"],
            "fast_math": item["fast_math"],
            "xclbin_path": str(xclbin_path),
            "insts_path": str(insts_path),
        }
        if item["action"] == "skip":
            entry["status"] = "skipped_existing"
            skipped += 1
            results.append(entry)
            continue

        for p in (xclbin_path, insts_path):
            if p.exists():
                p.unlink()

        t0 = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"ggml_xdna_{item['stem']}_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            proc = subprocess.run(
                item["argv"],
                cwd=str(tmp_path),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            elapsed = round(time.monotonic() - t0, 3)
            ok = (
                proc.returncode == 0
                and xclbin_path.is_file()
                and xclbin_path.stat().st_size > 0
                and insts_path.is_file()
                and insts_path.stat().st_size > 0
            )
            if ok:
                _cleanup_prj_dirs(out_dir, item["stem"], work_dir=tmp_path)
                entry.update({
                    "status": "compiled",
                    "compile_sec": elapsed,
                    "xclbin_bytes": xclbin_path.stat().st_size,
                    "insts_bytes": insts_path.stat().st_size,
                })
                compiled_ok += 1
            else:
                tail = (proc.stderr or proc.stdout or "")[-2000:]
                entry.update({
                    "status": "failed",
                    "returncode": proc.returncode,
                    "compile_sec": elapsed,
                    "error_tail": tail,
                })
                failed += 1
        results.append(entry)

    out = dict(plan)
    out["dry_run"] = False
    out["results"] = results
    out["execution_summary"] = {
        "compiled": compiled_ok,
        "skipped": skipped,
        "failed": failed,
        "ok": failed == 0,
    }

    if write_manifest:
        manifest = build_manifest(out)
        manifest_path = out_dir / "profile_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        out["manifest_path"] = str(manifest_path)

    return out


def build_manifest(plan_or_result: dict[str, Any]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for item in plan_or_result.get("bundles", []):
        xp = Path(item["xclbin_path"])
        ip = Path(item["insts_path"])
        present = xp.is_file() and ip.is_file()
        rec: dict[str, Any] = {
            "stem": item["stem"],
            "dtype": item["dtype"],
            "m_tile": item["m_tile"],
            "N": item["N"],
            "K": item["K"],
            "cols": item["cols"],
            "m_core": item["m_core"],
            "n_core": item["n_core"],
            "fast_math": item["fast_math"],
            "xclbin": xp.name,
            "insts": ip.name,
            "present": present,
        }
        if present:
            rec["xclbin_bytes"] = xp.stat().st_size
            rec["insts_bytes"] = ip.stat().st_size
            rec["xclbin_sha256"] = _sha256_file(xp)
            rec["insts_sha256"] = _sha256_file(ip)
        entries.append(rec)

    manifest: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST,
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "profile": plan_or_result["profile"],
        "out_dir": plan_or_result["out_dir"],
        "fast_math_mode": plan_or_result["fast_math_mode"],
        "m_tiles": plan_or_result["m_tiles"],
        "cols": plan_or_result["cols"],
        "bundles": entries,
    }
    if "gguf" in plan_or_result:
        manifest["gguf"] = plan_or_result["gguf"]
    return manifest


def list_profiles_payload() -> dict[str, Any]:
    profiles = []
    for name, prof in BUILTIN_PROFILES.items():
        profiles.append({
            "name": prof.name,
            "description": prof.description,
            "architecture": prof.architecture,
            "default_m_tiles": list(prof.default_m_tiles),
            "shape_count": len(prof.shapes),
            "shapes": [
                {
                    "dtype": s.dtype,
                    "N": s.N,
                    "K": s.K,
                    "n_core": s.n_core,
                    "count": s.count,
                    "note": s.note,
                }
                for s in prof.shapes
            ],
            "notes": list(prof.notes),
        })
    return {
        "schema": SCHEMA_PROFILES,
        "cache_root": str(DEFAULT_CACHE_DIR / "profiles"),
        "supported_dtypes": list(SUPPORTED_T1_DTYPES),
        "allowed_m_tiles": list(ALLOWED_M_TILES),
        "profiles": profiles,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="build_model_profile.py",
        description="Build or inspect model-targeted T1 NPU kernel profiles for ggml-xdna.",
    )
    p.add_argument("--list-profiles", action="store_true", help="list built-in profiles and exit")
    p.add_argument("--profile", default=None, help=f"named profile ({', '.join(BUILTIN_PROFILES)})")
    p.add_argument("--gguf", default=None, help="path to .gguf file for header-only shape auto-discovery")
    p.add_argument("--m-tiles", default="512,256", help="comma-separated M tiles (default: 512,256)")
    p.add_argument("--cols", type=int, default=8, choices=[4, 8], help="AIE2P array columns (default: 8)")
    fm_group = p.add_mutually_exclusive_group()
    fm_group.add_argument(
        "--fast-math",
        action="store_true",
        help="prefer BFP16 fast-math (_fm) where supported (default for q4k/bf16/f16)",
    )
    fm_group.add_argument(
        "--exact",
        action="store_true",
        help="compile exact BF16 variants only (no _fm suffix)",
    )
    p.add_argument("--top-k", type=int, default=None, help="with --gguf, compile only the top K shapes by FLOPs")
    p.add_argument("--out-dir", default=None, help="override output directory (default: ~/.cache/ggml-xdna/profiles/<profile>)")
    skip_group = p.add_mutually_exclusive_group()
    skip_group.add_argument("--skip-existing", dest="skip_existing", action="store_true", default=True,
                            help="skip bundles whose .xclbin and .insts.bin already exist (default)")
    skip_group.add_argument("--force", dest="skip_existing", action="store_false",
                            help="recompile even if bundles already exist")
    p.add_argument("--dry-run", action="store_true", help="print JSON compilation plan without invoking aiecc")
    p.add_argument("--write-manifest", action="store_true", help="write profile_manifest.json with sha256 metadata")
    p.add_argument("--ironenv", default=str(DEFAULT_IRONENV), help=f"IRON venv root (default: {DEFAULT_IRONENV})")
    p.add_argument("--kobj-dir", default=str(DEFAULT_KOBJ_DIR), help=f"Peano .o dir (default: {DEFAULT_KOBJ_DIR})")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_profiles:
        print(json.dumps(list_profiles_payload(), indent=2))
        return 0

    if not args.profile and not args.gguf:
        parser.error("specify --list-profiles, --profile <name>, or --gguf <path>")

    try:
        m_tiles = _parse_m_tiles(args.m_tiles)
    except ValueError as exc:
        parser.error(str(exc))

    if args.top_k is not None and args.top_k <= 0:
        parser.error("--top-k must be > 0")

    fast_math_mode = "exact" if args.exact else ("fast" if args.fast_math else "auto")

    gguf_info: dict[str, Any] | None = None
    profile_notes: tuple[str, ...] = ()

    if args.gguf:
        gguf_path = Path(args.gguf).expanduser()
        if not gguf_path.is_file():
            parser.error(f"--gguf file not found: {gguf_path}")
        try:
            gguf_info = discover_gguf_shapes(gguf_path, cols=args.cols, top_k=args.top_k)
        except GgufParseError as exc:
            parser.error(f"invalid GGUF file {gguf_path}: {exc}")
        shapes = list(gguf_info["compatible_shapes"])
        profile_name = args.profile or sanitize_profile_name(gguf_path.stem)
        if args.profile and args.profile in BUILTIN_PROFILES:
            profile_notes = BUILTIN_PROFILES[args.profile].notes
    else:
        if args.profile not in BUILTIN_PROFILES:
            parser.error(
                f"unknown built-in profile {args.profile!r}; choose from {', '.join(BUILTIN_PROFILES)} or pass --gguf"
            )
        prof = BUILTIN_PROFILES[args.profile]
        profile_name = prof.name
        shapes = list(prof.shapes)
        if args.top_k is not None:
            shapes = sorted(shapes, key=lambda s: -s.flops_weight)[:args.top_k]
        profile_notes = prof.notes

    out_dir = Path(args.out_dir).expanduser() if args.out_dir else (DEFAULT_CACHE_DIR / "profiles" / profile_name)

    plan = build_compile_plan(
        profile_name=profile_name,
        shapes=shapes,
        m_tiles=m_tiles,
        cols=args.cols,
        fast_math_mode=fast_math_mode,
        out_dir=out_dir,
        skip_existing=args.skip_existing,
        ironenv=Path(args.ironenv).expanduser(),
        kobj_dir=Path(args.kobj_dir).expanduser(),
        gguf_info=gguf_info,
        profile_notes=profile_notes,
    )

    if args.dry_run:
        if args.write_manifest:
            plan["manifest_preview"] = build_manifest(plan)
        print(json.dumps(plan, indent=2))
        return 0

    try:
        result = execute_compile_plan(plan, write_manifest=args.write_manifest)
    except RuntimeError as exc:
        print(f"build_model_profile: ERROR: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    return 0 if result["execution_summary"]["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
