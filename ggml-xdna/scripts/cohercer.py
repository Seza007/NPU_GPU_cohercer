#!/usr/bin/env python3
"""Portable CLI harness for NPU_GPU_cohercer & ggml-xdna.

Subcommands:
  doctor      Inspect kernel, /dev/accel/accel0, xrt-smi, GTT/UMA, binaries, and profiles.
  install     Build libggml-xdna.so, run CTest, and optionally install IRON/profiles.
  ctx-budget  Compute exact GTT/UMA memory budgets and safe context tiers from GGUF metadata.
  preflight   Estimate MoE GTT/RAM needs from a GGUF header and pick --n-cpu-moe.
  serve       Launch unmodified llama-server with Vulkan0 + XDNA0 Mode 2a NPU offload.
  harness     Configure open-source CLI/coding agent harnesses (e.g. OpenCode).
  status      Inspect running server health, memory pressure, and NPU telemetry.
  stop        Gracefully stop a running server so ggml-xdna flushes stats.json.
  slot        Save or restore a llama-server KV slot (requires serve --slot-dir).
  chat        OpenAI-compatible /v1/chat/completions client (single-shot or REPL).

Stdlib-only Python 3.10+. No third-party packages required.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping
import contextlib
import datetime as _dt
import fcntl
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import time
from typing import Any, NamedTuple
import urllib.error
import urllib.request

COHERCER_VERSION = "2.0.0"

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
        "moe": False,
        "llama_tree": "inkling",
        "llama_tree_xdna_only": True,
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": None,
        # Host prompt cache (llama-server --cache-ram) budget. Upstream defaults
        # to 8192 MiB, which does not fit a dense preset beside its weights.
        # 27b min MemAvailable was 2.1-2.5 GiB at ngl 36 / ctx 4096 (2026-12-12),
        # and the launch-guard floor has <0.5 GiB slack, so the host prompt
        # cache is off and a single context checkpoint is kept.
        "cache_ram_mib": 0,
        # Each 27b context checkpoint is ~150 MiB (recurrent state); the
        # upstream 32 would hold 4.7 GiB, and 2 still left the launch-guard
        # floor 0.11 GiB short at 19 GiB free. Always emitted by cohercer.
        "ctx_checkpoints": 1,
        # WP-O5: KV slot persistence stays off until K-S1 passes.
        "slot_dir": None,
        # Preset-pinned GGML_XDNA_* defaults (a value the user already exports wins).
        # The T1 q6k kernel is dequant-bound (~0.23 TFLOP/s on silicon, independent
        # of M) while the in-process CPU path runs q6k at ~2.4 TFLOP/s (2026-12-13
        # microbench, docs/notes/2026-12-13-t1-max-m-gate.md). q6k was 69.7% of the
        # 27b NPU T1 wall time (2026-12-12 row 17), so route every q6k matmul to
        # the CPU: ACCEL only claims M >= 32, so a max-M of 31 gates all of it
        # (GGML_XDNA_NPU_DECODE=1 would let M<32 through; use MIN_N_Q6_K then).
        # q4k stays on the NPU: ~2.2 TFLOP/s end to end in row 17, vs an in-server
        # CPU path of only ~1-1.5 TFLOP/s; export GGML_XDNA_T1_MAX_M_Q4K=31 to test it.
        "xdna_env": {"GGML_XDNA_T1_MAX_M_Q6K": "31"},
        # WP-L1a: MTP/NextN speculative decoding with the draft block's expert
        # weights on the CPU. Off by default; --mtp turns it on for one launch.
        "mtp_experts_cpu": False,
    },
    "9b": {
        "name": "9b",
        "preferred_filename": "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf",
        "globs": ("*9B*.gguf", "*9b*.gguf"),
        "profile": "qwen35-9b",
        "ngl": 99,
        "ctx": 32768,
        "kv_type": "q8_0",
        "alias": "qwen3.5-9b",
        "moe": False,
        "xdna": False,
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": None,
        "cache_ram_mib": 512,
        # ~50 MiB per 9b context checkpoint; cap the upstream 32.
        "ctx_checkpoints": 8,
        "slot_dir": None,
        # WP-L1a: MTP/NextN speculative decoding with the draft block's expert
        # weights on the CPU. Off by default; --mtp turns it on for one launch.
        "mtp_experts_cpu": False,
    },
    "9b-npu": {
        "name": "9b-npu",
        "preferred_filename": "Huihui-Qwen3.5-9B-abliterated.Q4_K_M.gguf",
        "globs": ("*9B*.gguf", "*9b*.gguf"),
        "profile": "qwen35-9b",
        "ngl": 16,
        "ctx": 32768,
        "kv_type": "q8_0",
        "alias": "qwen3.5-9b",
        "moe": False,
        "xdna": True,
        "llama_tree": "inkling",
        "llama_tree_xdna_only": True,
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": None,
        "cache_ram_mib": 512,
        # ~50 MiB per 9b context checkpoint; cap the upstream 32.
        "ctx_checkpoints": 8,
        "slot_dir": None,
        # WP-L1a: MTP/NextN speculative decoding with the draft block's expert
        # weights on the CPU. Off by default; --mtp turns it on for one launch.
        "mtp_experts_cpu": False,
    },
    "inkling": {
        "name": "inkling", "preferred_filename": "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf",
        "globs": ("*Inkling*2*Mini*.gguf", "*inkling2*.gguf"), "profile": "auto",
        "llama_tree": "inkling",
        "ngl": 99, "ctx": 32768, "kv_type": "q8_0", "alias": "inkling-2-mini",
        "moe": True,
        "load_mode": "mmap",
        "lazy_mode": "on",
        "no_repack": True,
        "requires_mmap": True,
        "fit": "off",
        # Inkling tuning defaults: derive physical-core pinning at runtime from
        # sysfs/affinity (8 threads, -C 0xff, --cpu-strict 1 on this 8C/16T host)
        # and fall back to llama.cpp defaults if topology is unreadable/ambiguous.
        # cpu_affinity accepts "auto" or {"mask", "range", "strict", "batch_mask",
        # "batch_range", "batch_strict"} (the -C/-Cr/--cpu-strict and -Cb/-Crb forms).
        "threads": "auto", "threads_batch": None, "cpu_affinity": "auto",
        "ubatch": 512, "batch": 2048, "flash_attn": "on", "xdna": True,
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": None,
        "cache_ram_mib": 1024,
        "cpu_moe_layers": None,
        "slot_dir": None,
        # WP-L1a: MTP/NextN speculative decoding with the draft block's expert
        # weights on the CPU. Off by default; --mtp turns it on for one launch.
        "mtp_experts_cpu": False,
    },
    "qwen4-35b": {
        "name": "qwen4-35b",
        "preferred_filename": "Qwen4-35B-A3B-IQ2_M.gguf",
        "globs": ("*Qwen4-35B-A3B*.gguf",),
        "profile": None,
        "xdna": False,
        "llama_tree": "qwen4",
        "ngl": 99,
        "ctx": 32768,
        "ctx_force_above": 131072,
        "parallel": 1,
        "kv_type": "q8_0",
        "ubatch": 512,
        "batch": 2048,
        "flash_attn": "on",
        "moe": True,
        "load_mode": "mmap",
        "lazy_mode": "on",
        "no_repack": True,
        # Q7: --no-op-offload pp512 228.6 vs 197.4 t/s at n-cpu-moe 8, tg equal.
        "op_offload": False,
        "fit": "off",
        "load_mtp": False,
        "requires_mmap": True,
        "mmproj": False,
        "spec": None,
        "threads": "auto",
        "threads_batch": None,
        "cpu_affinity": "auto",
        "alias": "qwen4-35b-a3b",
        "moe_cache_mib": 0,
        "moe_cache_cpu_share": None,
        "cache_ram_mib": 512,  # 1024 left qwen4 N=11 0.14 GiB under the launch-guard floor at 19 GiB free (2026-12-12)
        # Run 20 (docs/results, 2026-12-13): `--spec-type ngram-mod` with n-match 24 /
        # n-min 48 / n-max 64 gave 1.21x aggregate decode on a real agent trace
        # (53% acceptance, worst row 0.79x). Default REVERTED to off the same day:
        # row 24 quality check found 6 clear (margin > 0.5) non-argmax tokens over
        # 7168 generated vs 1 for the no-speculation baseline, so the compare
        # contract (candidate <= baseline) failed (docs/notes/2026-12-13-ngram-spec-default.md).
        # --ngram-spec stays an explicit opt-in (same 24/48/64 flags, same memory charge).
        "ngram_spec": False,
        # WP-L4a: None keeps --n-cpu-moe first-N placement; a spec like "10-21"
        # selects an explicit expert-layer set and emits -ot instead.
        "cpu_moe_layers": None,
        "slot_dir": None,
        # WP-L1a: MTP/NextN speculative decoding with the draft block's expert
        # weights on the CPU. Off by default; --mtp turns it on for one launch.
        "mtp_experts_cpu": False,
        # WP-O5: qwen4exp keeps recurrent (GDN) state in 30 of its 40 layers, so
        # slot restore needs context checkpoints (-ctxcp/--ctx-checkpoints in
        # ~/llama.cpp-qwen4 common/arg.cpp:1689; upstream default 32,
        # n_ctx_checkpoints in common/common.h:662).
        # 2026-12-13 (docs/notes/2026-12-13-guard-refusals.md): the guard charges
        # every checkpoint at its worst case (63.1 MiB each, 1.97 GiB for 32) and
        # that alone pushed the qwen4 default 0.2-0.8 GiB under the launch-guard
        # floor at 18-19 GiB MemAvailable. 8 keeps 0.49 GiB, always emitted, so
        # the server and the budget agree. Pass --extra-arg=--ctx-checkpoints=32
        # on a machine with free RAM for more prefix-reuse points.
        "ctx_checkpoints": 8,
    },
}

MODEL_MODE_HELP: str = (
    "Model modes (serve presets):\n"
    "  27b        Qwen 3.8 27B dense (qwen38-27b profile) - dense memory check\n"
    "  9b         Qwen 3.5 9B dense fast path (qwen35-9b profile) - plain Vulkan, -ngl 99, "
    "dense memory check\n"
    "  9b-npu     Qwen 3.5 9B dense hybrid demo (qwen35-9b profile) - -ngl 16 + XDNA NPU, "
    "dense memory check\n"
    "  inkling    Inkling 2 Mini MoE (auto profile) - mmap+lazy MoE --n-cpu-moe preflight, "
    "physical-core pinning (-t/-C/--cpu-strict)\n"
    "  qwen4-35b  Qwen4 35B-A3B MoE (XDNA off, mmap+lazy PLE) - MoE --n-cpu-moe preflight, "
    "guarded scope"
)

KV_BPE: dict[str, float] = {
    "f32": 4.0,
    "bf16": 2.0,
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

# ggml tensor type id -> (name, elements per block, bytes per block). Values match
# ggml_blck_size()/ggml_type_size(); removed ids (4, 5, 31-33, 36-38) are absent.
GGML_TYPE_LAYOUT: dict[int, tuple[str, int, int]] = {
    0: ("f32", 1, 4),
    1: ("f16", 1, 2),
    2: ("q4_0", 32, 18),
    3: ("q4_1", 32, 20),
    6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24),
    8: ("q8_0", 32, 34),
    9: ("q8_1", 32, 36),
    10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110),
    12: ("q4_k", 256, 144),
    13: ("q5_k", 256, 176),
    14: ("q6_k", 256, 210),
    15: ("q8_k", 256, 292),
    16: ("iq2_xxs", 256, 66),
    17: ("iq2_xs", 256, 74),
    18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50),
    20: ("iq4_nl", 32, 18),
    21: ("iq3_s", 256, 110),
    22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136),
    24: ("i8", 1, 1),
    25: ("i16", 1, 2),
    26: ("i32", 1, 4),
    27: ("i64", 1, 8),
    28: ("f64", 1, 8),
    29: ("iq1_m", 256, 56),
    30: ("bf16", 1, 2),
    34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66),
    39: ("mxfp4", 32, 17),
    40: ("nvfp4", 64, 36),  # 4 UE4M3 scales + 32 bytes of packed E2M1 values
    41: ("q1_0", 128, 18),
    42: ("q2_0", 64, 18),
    43: ("f8_e4m3", 1, 1),
}

# Per-layer metadata arrays that must be kept even for models with many blocks.
_GGUF_PER_LAYER_SUFFIXES: tuple[str, ...] = (
    ".attention.head_count",
    ".attention.head_count_kv",
    ".attention.sliding_window_pattern",
    ".attention.recurrent_layers",
    ".attention.compress_ratios",
)

# Same pattern llama.cpp uses for --n-cpu-moe (LLM_FFN_EXPS_REGEX).
_MOE_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch|)exps")

# Q6/Q7 (2026-12-06): Qwen4 IQ2_M ran ~0.48 GiB above the 0.5 GiB estimate
# (N=6/7 hit 10.95-10.97 GiB GTT vs the 10.88 GiB stop rule), so the base
# compute margin is 1 GiB at the default -ub 512.
MOE_COMPUTE_MARGIN_BYTES = _GIB
# WP-L3 (2026-12-12): a Qwen4 N=11 sweep measured peak GTT 9.97 GiB at -ub 512,
# 10.77 GiB at -ub 1024, and >=10.92 GiB (guard kill) at -ub 2048. Vulkan's
# compute scratch grows with the micro-batch, so a fixed 1 GiB margin under-
# estimated -ub 2048. Scale above the 512 baseline by the measured slope:
# (10.77 - 9.97) GiB / (1024 - 512) tokens = 1.6 MiB/token.
MOE_COMPUTE_UBATCH_BASE = 512
MOE_COMPUTE_UBATCH_SLOPE_BYTES = (8 * _MIB) // 5
# A larger logical batch can additionally size logits/output staging. It has no
# measured data point, so account conservatively above the 2048 default.
MOE_COMPUTE_BATCH_BASE = 2048
MOE_COMPUTE_BATCH_SLOPE_BYTES = _MIB // 2


def compute_moe_compute_margin_bytes(ubatch: int = MOE_COMPUTE_UBATCH_BASE, batch: int = MOE_COMPUTE_BATCH_BASE) -> int:
    """GTT compute/scratch margin for a ``-ub``/``-b`` pair.

    ``-ub 512``/``-b 2048`` keeps the historical 1 GiB margin. Above that the
    margin grows with the micro-batch (measured WP-L3 slope) and, more
    conservatively, with any logical batch beyond ``max(ubatch, 2048)``.
    """
    ub = max(int(ubatch), 0)
    ba = max(int(batch), 0)
    margin = MOE_COMPUTE_MARGIN_BYTES
    margin += max(ub - MOE_COMPUTE_UBATCH_BASE, 0) * MOE_COMPUTE_UBATCH_SLOPE_BYTES
    margin += max(ba - max(ub, MOE_COMPUTE_BATCH_BASE), 0) * MOE_COMPUTE_BATCH_SLOPE_BYTES
    return margin


# Same value as xdna-memguard DEFAULT_MAX_GTT_BYTES (tools/memguard/src/cli.rs) and §7.2 rule 5.
GTT_STOP_BYTES = int(10.88 * _GIB)
# WP-O1: the moe-cache arena is a Vulkan0 allocation, so the preflight adds its
# size plus this slack to gtt_need (plan §6, K-C1 cells).
MOE_CACHE_SLACK_BYTES = 64 * _MIB
MOE_CACHE_FLAGS = ("--moe-cache-mib", "--moe-cache-cpu-share")
# llama-server's host prompt cache (-cram/--cache-ram, default 8192 MiB in
# ~/llama.cpp-qwen4 common/common.h:664-666) and its context checkpoints
# (-ctxcp/--ctx-checkpoints, default 32 per slot, common/common.h:661-662) are
# anonymous RAM held for the server's whole lifetime. Neither was budgeted
# before, so a long /completion session grew anon RAM by ~10 GiB on this
# 22.75 GiB UMA host until xdna-memguard killed the server.
CACHE_RAM_FLAGS = ("-cram", "--cache-ram")
CACHE_RAM_ENV = "LLAMA_ARG_CACHE_RAM"
# Cohercer's budget when the model has no preset (the MoE preset value).
# Upstream's own default is 8192 MiB (common/common.h:664-666), which is what
# cohercer must never let a launch inherit silently.
CACHE_RAM_DEFAULT_MIB = 1024
CTX_CHECKPOINT_FLAGS = ("-ctxcp", "--ctx-checkpoints", "--swa-checkpoints")
CTX_CHECKPOINT_ENV = "LLAMA_ARG_CTX_CHECKPOINTS"
CTX_CHECKPOINTS_DEFAULT = 32
# Used only when a GGUF names recurrent/SWA state that the estimator cannot
# size. Sized just above the measured qwen4exp checkpoint (63.1 MiB): 30
# recurrent layers x (conv 24,576 + ssm 524,288) F32 elements.
CTX_CHECKPOINT_FALLBACK_BYTES = 64 * _MIB
# "<llama-server> --help" flags found per resolved binary path (WP-O1 detection cache).
_MOE_CACHE_FLAG_SUPPORT_CACHE: dict[str, frozenset[str]] = {}
_CACHE_RAM_FLAG_SUPPORT_CACHE: dict[str, bool] = {}
_NGRAM_SPEC_SUPPORT_CACHE: dict[str, bool] = {}
MOE_RAM_MARGIN_BYTES = _GIB // 2
DEFAULT_UMA_BUDGET_BYTES = int(18.25 * _GIB)
GUARD_MARGIN_BYTES = _GIB
DEFAULT_GUARD_SWAP_BYTES = 2 * _GIB
GTT_CHARGED_DEFAULT = False
CPU_MOE_ALL = -1
# WP-L4a: cap for --cpu-moe-layers leaves parsed before the GGUF header is read.
# Real trunks are far smaller (Qwen4 27B: 64 blocks), so an explicit set above
# this is a typo such as "0-999999999" and must fail cheaply.
CPU_MOE_LAYERS_MAX_EXPLICIT = 1024
# llama.cpp applies the first ``-ot`` that matches (env first, then argv, each
# with std::regex_search). An extra user override therefore changes placement
# behind the preflight's back (WP-L4a review: High).
_OVERRIDE_TENSOR_FLAGS = ("-ot", "--override-tensor")
_OVERRIDE_TENSOR_ENV = ("LLAMA_ARG_OVERRIDE_TENSOR",)
# Present only in a llama.cpp tree whose Vulkan backend can run NVFP4 weights with .scale.
VULKAN_NVFP4_SCALE_MARKER = Path("ggml/src/ggml-vulkan/vulkan-shaders/mul_mat_scale.comp")
# Matmul weight types ggml-xdna claims in accel mode (is_npu_supported_weight_dtype in
# src/ggml-xdna.cpp: the k_types table of src/xdna-seq.cpp minus q8_0 and nvfp4).
XDNA_WEIGHT_TYPES = frozenset({"bf16", "f16", "q4_0", "q4_k", "q5_k", "q6_k"})

# Environment that registers/controls ggml-xdna. ``serve`` sets these only when
# the backend is enabled, and drops inherited copies from the child when it is not.
XDNA_ENV_KEYS: tuple[str, ...] = (
    "GGML_BACKEND_PATH",
    "GGML_XDNA_MODE",
    "GGML_XDNA_PROFILE",
    "GGML_XDNA_FAST_MATH",
    "GGML_XDNA_STATS",
    "GGML_XDNA_STATS_OUT",
    "GGML_XDNA_LOG_LEVEL",
    "GGML_XDNA_CLAIM_MUL_MAT_ID",
    "GGML_XDNA_ALLOW_T2",
    "GGML_XDNA_MIN_N",
    "GGML_XDNA_MIN_N_Q4_K",
    "GGML_XDNA_MIN_N_Q5_K",
    "GGML_XDNA_MIN_N_Q6_K",
    "GGML_XDNA_MIN_N_Q4_0",
    "GGML_XDNA_MIN_N_Q8_0",
    "GGML_XDNA_MIN_N_BF16",
    "GGML_XDNA_MIN_N_F16",
    "GGML_XDNA_T1_MAX_M",
    "GGML_XDNA_T1_MAX_M_Q4K",
    "GGML_XDNA_T1_MAX_M_Q5K",
    "GGML_XDNA_T1_MAX_M_Q6K",
    "GGML_XDNA_T2_STREAM_CACHE",
)

# Affinity knobs map to llama.cpp's exact flags (common/arg.cpp): -C/--cpu-mask,
# -Cr/--cpu-range, --cpu-strict, and the -Cb/-Crb/--cpu-strict-batch variants.
INKLING_TUNING_FLAGS: tuple[tuple[str, str], ...] = (
    ("threads", "--threads"),
    ("threads_batch", "--threads-batch"),
    ("cpu_mask", "--cpu-mask"),
    ("cpu_range", "--cpu-range"),
    ("cpu_strict", "--cpu-strict"),
    ("cpu_mask_batch", "--cpu-mask-batch"),
    ("cpu_range_batch", "--cpu-range-batch"),
    ("cpu_strict_batch", "--cpu-strict-batch"),
    ("flash_attn", "--flash-attn"),
)

# WP-O5 (T3 KV persistence): llama-server --slot-save-path + /slots/0?action=save|restore.
# Slot files are writes, so they must land on a POSIX filesystem: §7.2.8 forbids
# writing to the ADATA SSD, which is ntfs3 under /run/media.
SLOT_DIR_DEFAULT = "~/.cache/cohercer/slots"
SLOT_QUOTA_MIB_DEFAULT = 4096
SLOT_FILE_PREFIX = "cohercer-"
SLOT_FILE_SUFFIX = ".bin"
SLOT_FILE_GLOB = f"{SLOT_FILE_PREFIX}*{SLOT_FILE_SUFFIX}"
SLOT_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
SLOT_ALLOWED_FSTYPES: frozenset[str] = frozenset({"ext4", "xfs", "btrfs"})
SLOT_REFUSED_FSTYPES: frozenset[str] = frozenset({"ntfs3", "ntfs", "fuseblk", "exfat", "vfat"})
SLOT_PRUNE_MIN_AGE_SECONDS = 60.0
SLOT_LOCK_FILENAME = ".cohercer-slot.lock"
ADATA_MOUNT_PREFIX = "/run/media/"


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
    # llama.cpp-inkling (backend API v3) is a fallback only: `install` builds the
    # default ggml-xdna/build against this root, which the API v2 presets load.
    candidates.extend([
        Path.home() / "llama.cpp",
        root / "llama.cpp",
        Path.home() / "llama.cpp-inkling",
    ])
    for cand in candidates:
        if (cand / "CMakeLists.txt").is_file() or (cand / "ggml" / "include").is_dir():
            return cand
    return None


def _load_sibling_module(name: str) -> Any:
    """Import a sibling module from ``ggml-xdna/scripts/`` without polluting sys.path."""
    if name in sys.modules:
        return sys.modules[name]
    try:
        return __import__(name)
    except ImportError:
        path = Path(__file__).resolve().parent / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load sibling module {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def select_serve_toolchain(
    preset: dict[str, Any] | None,
    repo_root: Path,
    notices: list[str] | None = None,
    load_xdna: bool | None = None,
) -> tuple[Path | None, Path]:
    """Return (llama-server, backend .so) for serving; the pair must share a backend API.

    ``llama_tree`` selects the checkout: ``inkling`` → ~/llama.cpp-inkling and
    ``qwen4`` → ~/llama.cpp-qwen4, both with ggml-xdna/build-v3. A ``qwen4``
    tree without a built llama-server falls back to the inkling tree with a
    notice. A preset with ``llama_tree_xdna_only`` requests its tree only while
    ggml-xdna loads (``load_xdna``): a ``--no-xdna`` run keeps the default tree,
    and a missing inkling tree or build-v3 plugin falls back to the default
    tree and plugin with a notice. LLAMA_CPP_DIR and GGML_BACKEND_PATH still
    override either half.
    """
    llama_dir: Path | None = None
    backend_so = discover_backend_so(repo_root=repo_root)
    inkling_dir = Path.home() / "llama.cpp-inkling"
    qwen4_dir = Path.home() / "llama.cpp-qwen4"
    env_llama = bool(os.environ.get("LLAMA_CPP_DIR", "").strip())
    env_backend = bool(os.environ.get("GGML_BACKEND_PATH", "").strip())
    tree = str(preset.get("llama_tree") or "") if preset else ""
    if preset and preset.get("name") == "inkling":
        tree = "inkling"
    if tree and load_xdna is False and preset and preset.get("llama_tree_xdna_only"):
        tree = ""
    if tree == "qwen4" and not (qwen4_dir / "build" / "bin" / "llama-server").is_file():
        if notices is not None:
            notices.append(
                "llama_tree=qwen4 requested but ~/llama.cpp-qwen4/build/bin/llama-server is missing; "
                "falling back to the inkling tree (~/llama.cpp-inkling)"
            )
        tree = "inkling"
    v3_backend = repo_root / "ggml-xdna" / "build-v3" / "libggml-xdna.so"
    if tree == "inkling" and preset and preset.get("llama_tree_xdna_only"):
        missing: list[str] = []
        if not env_llama and not (inkling_dir / "build" / "bin" / "llama-server").is_file():
            missing.append("~/llama.cpp-inkling/build/bin/llama-server")
        if not env_backend and not v3_backend.is_file():
            missing.append("ggml-xdna/build-v3/libggml-xdna.so")
        if missing:
            if notices is not None:
                notices.append(
                    f"llama_tree=inkling requested but {' and '.join(missing)} "
                    f"{'are' if len(missing) > 1 else 'is'} missing; falling back to the default "
                    "llama.cpp tree and ggml-xdna/build plugin"
                )
            tree = ""
    if tree == "qwen4":
        if not env_llama:
            llama_dir = qwen4_dir
        if not env_backend:
            backend_so = v3_backend
    elif tree == "inkling" and (inkling_dir / "build" / "bin" / "llama-server").is_file():
        if not env_llama:
            llama_dir = inkling_dir
        if not env_backend:
            backend_so = v3_backend
    return discover_llama_binary("llama-server", repo_root=repo_root, llama_dir=llama_dir), backend_so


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


# ---------------------------------------------------------------------------
# KV slot persistence helpers (WP-O5)
# ---------------------------------------------------------------------------
def default_slot_dir() -> Path:
    """Default cohercer KV slot directory (``--slot-dir`` with no path)."""
    return Path(SLOT_DIR_DEFAULT).expanduser()


def slot_fstype(path: str | Path) -> str | None:
    """Filesystem type backing ``path`` via ``findmnt -n -o FSTYPE -T`` (mockable).

    ``findmnt -T`` needs an existing path, so probe the nearest existing ancestor:
    the slot directory is checked before it is created. Returns ``None`` when
    findmnt cannot answer.
    """
    probe = Path(path).expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    code, out, _err = _run_bounded(["findmnt", "-n", "-o", "FSTYPE", "-T", str(probe)])
    if code != 0:
        return None
    for line in out.splitlines():
        text = line.strip()
        if text:
            return text
    return None


def _slot_path_under_adata(path: str | Path) -> bool:
    text = os.path.abspath(os.path.expanduser(str(path)))
    return text == ADATA_MOUNT_PREFIX.rstrip("/") or text.startswith(ADATA_MOUNT_PREFIX)


def _validate_slot_fstype(fstype: str | None, path: str | Path) -> None:
    if fstype is None or not fstype.strip():
        raise CohercerError(
            f"refusing slot directory {path}: could not determine filesystem type via findmnt "
            f"(allowed: {', '.join(sorted(SLOT_ALLOWED_FSTYPES))})"
        )
    normalized = fstype.strip().lower()
    if normalized not in SLOT_ALLOWED_FSTYPES:
        raise CohercerError(
            f"refusing slot directory {path}: filesystem {fstype!r} is not allowed for KV slots "
            f"(allowed: {', '.join(sorted(SLOT_ALLOWED_FSTYPES))})"
        )


def check_slot_dir(path: str | Path) -> Path:
    """Validate slot directory path and filesystem without creating it.

    Refuses ``/run/media/`` (including via symlinks) and any filesystem not in
    :data:`SLOT_ALLOWED_FSTYPES` (failing closed if ``findmnt`` cannot answer).
    """
    raw = os.path.abspath(os.path.expanduser(str(path)))
    resolved = os.path.realpath(raw)
    for candidate in (raw, resolved):
        if _slot_path_under_adata(candidate):
            raise CohercerError(
                f"refusing slot directory {path}: {ADATA_MOUNT_PREFIX} is the ADATA SSD mount, "
                "which §7.2.8 keeps read-only; use an ext4/xfs/btrfs path such as ~/.cache/cohercer/slots"
            )
    _validate_slot_fstype(slot_fstype(resolved), path)
    return Path(resolved)


def _is_slot_bin_name(name: str) -> bool:
    return (
        name.startswith(SLOT_FILE_PREFIX)
        and name.endswith(SLOT_FILE_SUFFIX)
        and len(name) >= len(SLOT_FILE_PREFIX) + len(SLOT_FILE_SUFFIX)
    )


@contextlib.contextmanager
def _slot_dir_lock(slot_dir: Path):
    """Acquire an exclusive advisory lock on ``slot_dir/.cohercer-slot.lock``."""
    lock_path = slot_dir / SLOT_LOCK_FILENAME
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def prune_slot_dir(
    slot_dir: str | Path,
    quota_bytes: int,
    *,
    min_age_seconds: float = SLOT_PRUNE_MIN_AGE_SECONDS,
) -> list[Path]:
    """Delete only ``cohercer-*.bin`` regular files, oldest mtime first, until under quota.

    Skips symlinks, non-regular files, subdirectories (never recurses), and files
    modified within ``min_age_seconds`` (default 60 s).
    """
    directory = Path(slot_dir)
    try:
        if not stat.S_ISDIR(os.lstat(directory).st_mode):
            return []
    except OSError:
        return []

    removed: list[Path] = []
    with _slot_dir_lock(directory):
        entries: list[tuple[float, str, int, Path]] = []
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if not _is_slot_bin_name(entry.name):
                        continue
                    candidate = directory / entry.name
                    try:
                        file_stat = os.lstat(candidate)
                    except OSError:
                        continue
                    if stat.S_ISREG(file_stat.st_mode):
                        entries.append((file_stat.st_mtime, entry.name, file_stat.st_size, candidate))
        except OSError:
            return []

        total = sum(entry[2] for entry in entries)
        now = time.time()
        for mtime, _name, size, path in sorted(entries):
            if total <= quota_bytes:
                break
            if now - mtime < min_age_seconds:
                continue
            try:
                cur_stat = os.lstat(path)
            except OSError:
                continue
            if not stat.S_ISREG(cur_stat.st_mode):
                continue
            if time.time() - cur_stat.st_mtime < min_age_seconds:
                continue
            try:
                os.unlink(path)
            except OSError:
                continue
            total -= size
            removed.append(path)
    return removed


def ensure_slot_dir(path: str | Path, quota_bytes: int) -> tuple[Path, list[Path]]:
    """Validate the slot directory, create it (0o700), re-verify realpath, and prune."""
    pre_checked = check_slot_dir(path)
    pre_checked.mkdir(parents=True, mode=0o700, exist_ok=True)
    real_dir = Path(os.path.realpath(pre_checked))
    try:
        dir_stat = os.lstat(real_dir)
    except OSError as exc:
        raise CohercerError(f"slot directory {real_dir} is inaccessible: {exc}") from exc
    if not stat.S_ISDIR(dir_stat.st_mode):
        raise CohercerError(f"refusing slot directory {path}: {real_dir} is not a directory")
    if _slot_path_under_adata(real_dir):
        raise CohercerError(
            f"refusing slot directory {path}: resolved path {real_dir} is under {ADATA_MOUNT_PREFIX}"
        )
    _validate_slot_fstype(slot_fstype(real_dir), real_dir)
    return real_dir, prune_slot_dir(real_dir, quota_bytes)


def resolve_slot_dir(
    cli_value: str | Path | None,
    preset: dict[str, Any] | None,
) -> Path | None:
    """Resolve ``--slot-dir`` (bare flag means the default) or a preset key.

    ``None`` keeps KV slot persistence off, which is the default until K-S1 passes.
    """
    value = cli_value if cli_value is not None else (preset.get("slot_dir") if preset else None)
    if value is None:
        return None
    text = str(value).strip()
    return Path(text).expanduser() if text else default_slot_dir()


def validate_slot_name(name: str) -> str:
    """Reject names that could escape the slot store or confuse the quota glob."""
    if not SLOT_NAME_RE.fullmatch(name):
        raise CohercerError(
            f"invalid slot name {name!r}: use 1-64 characters from [A-Za-z0-9_-]"
        )
    return name


def build_slot_request(
    action: str,
    name: str,
    host: str = "127.0.0.1",
    port: int = 8080,
) -> tuple[str, dict[str, str]]:
    """Build the ``/slots/0?action=save|restore`` URL and JSON body for a slot."""
    if action not in ("save", "restore"):
        raise CohercerError(f"unknown slot action {action!r}; use save or restore")
    filename = f"{SLOT_FILE_PREFIX}{validate_slot_name(name)}{SLOT_FILE_SUFFIX}"
    return f"http://{host}:{int(port)}/slots/0?action={action}", {"filename": filename}


def is_moe_model_mode(preset: dict[str, Any] | None, model_path: str | Path | None = None) -> bool:
    """True when the selected model mode is MoE and needs the MoE preflight.

    A built-in preset declares its own mode. Only an unknown model (no preset)
    falls back to its GGUF header: ``expert_count`` > 0 or expert tensors.
    """
    if preset is not None:
        return bool(preset.get("moe", False))
    if model_path is None:
        return False
    try:
        gguf = read_gguf_model_tensors(model_path)
    except CohercerError:
        return False
    meta = gguf["metadata"]
    arch = str(meta.get("general.architecture", "llama"))
    if int(meta.get(f"{arch}.expert_count", 0) or 0) > 0:
        return True
    # Some MoE GGUFs omit expert_count; fall back to the expert tensor names.
    return bool(moe_expert_bytes_by_layer(gguf.get("tensors") or []))


def parse_cpu_list(text: str) -> set[int] | None:
    """Parse a Linux sysfs cpulist string (e.g. '0,8' or '0-3,8-11') into CPU IDs."""
    cleaned = text.strip()
    if not cleaned:
        return None
    cpus: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            return None
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2 or not bounds[0].isdigit() or not bounds[1].isdigit():
                return None
            lo, hi = int(bounds[0]), int(bounds[1])
            if lo > hi:
                return None
            cpus.update(range(lo, hi + 1))
        elif token.isdigit():
            cpus.add(int(token))
        else:
            return None
    return cpus or None


def derive_physical_core_affinity(
    sysfs_cpu_root: str | Path | None = None,
    allowed_cpus: set[int] | list[int] | tuple[int, ...] | None = None,
) -> tuple[int, dict[str, Any]] | None:
    """Derive one logical CPU per physical core within the allowed CPU set.

    Reads Linux sysfs ``thread_siblings_list`` for each allowed online CPU and
    picks the lowest-numbered allowed sibling per physical core. Returns
    ``(thread_count, {"mask": hex_mask, "strict": 1})`` or ``None`` if the
    process affinity or sysfs topology is unreadable or ambiguous.
    """
    if allowed_cpus is None:
        try:
            allowed = set(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            return None
    else:
        try:
            allowed = {int(c) for c in allowed_cpus}
        except (TypeError, ValueError):
            return None

    if not allowed or any(c < 0 for c in allowed):
        return None

    cpu_root = Path("/sys/devices/system/cpu") if sysfs_cpu_root is None else Path(sysfs_cpu_root)
    if not cpu_root.is_dir():
        return None

    seen_groups: set[frozenset[int]] = set()
    selected_cpus: list[int] = []

    for cpu_id in sorted(allowed):
        cpu_dir = cpu_root / f"cpu{cpu_id}"
        online_path = cpu_dir / "online"
        if online_path.exists():
            try:
                if online_path.read_text(encoding="utf-8").strip() == "0":
                    continue
            except OSError:
                return None

        siblings_path = cpu_dir / "topology" / "thread_siblings_list"
        if not siblings_path.is_file():
            return None
        try:
            siblings = parse_cpu_list(siblings_path.read_text(encoding="utf-8"))
        except OSError:
            return None
        if siblings is None or cpu_id not in siblings:
            return None

        group = frozenset(siblings)
        if group not in seen_groups:
            if any(group & existing for existing in seen_groups):
                return None
            seen_groups.add(group)
            selected_cpus.append(cpu_id)

    if not selected_cpus:
        return None

    mask = 0
    for cpu_id in selected_cpus:
        mask |= 1 << cpu_id
    return len(selected_cpus), {"mask": hex(mask), "strict": 1}


GGML_MAX_N_THREADS = 512


def _coerce_cpu_affinity(settings: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize the llama.cpp CPU-affinity flags for the inkling preset."""
    out: dict[str, Any] = {}
    for key, flag in (("mask", "--cpu-mask"), ("batch_mask", "--cpu-mask-batch")):
        value = settings.get(key)
        if value is None:
            continue
        text = str(value)
        if not re.fullmatch(r"(?:0x)?[0-9a-fA-F]+", text):
            raise CohercerError(
                f"{flag} expects hex digits (with optional lowercase 0x prefix), got {text!r}"
            )
        out[key] = text
    for key, flag in (("range", "--cpu-range"), ("batch_range", "--cpu-range-batch")):
        value = settings.get(key)
        if value is None:
            continue
        text = str(value)
        if not re.fullmatch(r"\d+-\d+", text):
            raise CohercerError(f"{flag} expects lo-hi, got {text!r}")
        lo_str, hi_str = text.split("-", 1)
        lo, hi = int(lo_str), int(hi_str)
        if lo > hi:
            raise CohercerError(f"{flag} expects lo <= hi, got {text!r}")
        if hi >= GGML_MAX_N_THREADS:
            raise CohercerError(f"{flag} CPU index must be < {GGML_MAX_N_THREADS}, got {text!r}")
        out[key] = text
    for key, flag in (("strict", "--cpu-strict"), ("batch_strict", "--cpu-strict-batch")):
        value = settings.get(key)
        if value is None:
            continue
        if isinstance(value, bool):
            raise CohercerError(f"{flag} expects 0 or 1, got {value!r}")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise CohercerError(f"{flag} expects 0 or 1, got {value!r}") from exc
        if number not in (0, 1):
            raise CohercerError(f"{flag} expects 0 or 1, got {value!r}")
        out[key] = number
    return out


def _affinity_popcount(mask_text: str | None, range_text: str | None) -> int | None:
    """Return the combined CPU count of a validated mask and/or range, or None."""
    if mask_text is None and range_text is None:
        return None
    bits = 0
    if mask_text is not None:
        hex_digits = mask_text[2:] if mask_text.startswith("0x") else mask_text
        hex_digits = hex_digits[-128:]
        bits |= int(hex_digits, 16)
    if range_text is not None:
        lo_str, hi_str = range_text.split("-", 1)
        lo, hi = int(lo_str), int(hi_str)
        bits |= ((1 << (hi - lo + 1)) - 1) << lo
    return bits.bit_count()


def _inkling_tuning_requested(args: argparse.Namespace) -> list[str]:
    """Return the inkling-only CLI flags the caller actually set."""
    return [flag for attr, flag in INKLING_TUNING_FLAGS if getattr(args, attr, None) is not None]


def resolve_serve_tuning(
    args: argparse.Namespace,
    preset: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve serve CPU/backend tuning from preset values and CLI overrides.

    MoE presets (``inkling``, ``qwen4-35b``) apply preset tuning keys and accept
    CLI overrides. Dense Qwen presets (27b, ``9b``, ``9b-npu``) keep their
    previous command: the tuning flags are rejected, while ``--ubatch``/``--batch``
    stay the general serve flags they always were. Their preset ``xdna`` key is
    still honored (``9b`` is the plain-Vulkan fast path).

    ``--no-xdna`` is accepted wherever ggml-xdna would otherwise load (any
    preset without ``xdna: false``), so a preset can be A/B'd against a stock
    Vulkan+CPU run at the same ``-ngl``. It only drops the backend env; ``-ngl``
    and ``-dev`` are untouched, so layers not offloaded to Vulkan stay on CPU.
    """
    supports_tuning = bool(preset and preset.get("moe", False))
    preset_xdna = preset.get("xdna", True) is not False if preset else True
    no_xdna = bool(getattr(args, "no_xdna", False))
    if not supports_tuning:
        requested = _inkling_tuning_requested(args)
        if getattr(args, "xdna", None) is not None:
            requested.append("--xdna")
        # Only a preset that would otherwise load ggml-xdna opts out of it;
        # ``9b`` (xdna=false) and preset-less runs keep their old refusal.
        if no_xdna and not (preset and preset_xdna):
            requested.append("--no-xdna")
        if requested:
            raise CohercerError(
                f"{', '.join(requested)} is not supported for this preset: CPU threads, affinity, "
                "flash-attention, and backend loading are inkling/qwen4-35b only, and --no-xdna "
                "needs a preset that loads ggml-xdna."
            )
        return {
            "threads": None,
            "threads_batch": None,
            "cpu_affinity": {},
            "ubatch": int(args.ubatch) if getattr(args, "ubatch", None) is not None else 512,
            "batch": int(args.batch) if getattr(args, "batch", None) is not None else 2048,
            "flash_attn": "on",
            "xdna": preset_xdna and not no_xdna,
        }

    preset = preset or {}
    preset_threads = preset.get("threads")
    preset_affinity_raw = preset.get("cpu_affinity")
    cli_threads = getattr(args, "threads", None)
    cli_has_affinity = any(
        getattr(args, attr, None) is not None
        for attr in (
            "cpu_mask", "cpu_range", "cpu_strict",
            "cpu_mask_batch", "cpu_range_batch", "cpu_strict_batch",
        )
    )
    # Auto thread count and auto affinity are applied only together as the measured pair.
    # If the user overrides --threads or any affinity key, drop the auto pair completely.
    auto_pair_allowed = (cli_threads is None) and (not cli_has_affinity)
    if (preset_threads == "auto" or preset_affinity_raw == "auto") and auto_pair_allowed:
        topo = derive_physical_core_affinity()
        topo_threads, topo_affinity = topo if topo is not None else (None, {})
    else:
        topo_threads, topo_affinity = (None, {})

    def _pick(attr: str, key: str) -> Any:
        value = getattr(args, attr, None)
        return value if value is not None else preset.get(key)

    if cli_threads is not None:
        threads = cli_threads
    elif preset_threads == "auto":
        threads = topo_threads
    else:
        threads = preset_threads
    threads_batch = _pick("threads_batch", "threads_batch")
    for flag, value in (("--threads", threads), ("--threads-batch", threads_batch)):
        if value is None:
            continue
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise CohercerError(f"{flag} expects a positive thread count, got {value!r}") from exc
        if number < 1:
            raise CohercerError(f"{flag} expects a positive thread count, got {value!r}")

    if preset_affinity_raw == "auto":
        preset_affinity = topo_affinity
    elif isinstance(preset_affinity_raw, dict):
        preset_affinity = preset_affinity_raw
    else:
        preset_affinity = {}
    affinity = _coerce_cpu_affinity({
        "mask": getattr(args, "cpu_mask", None) if getattr(args, "cpu_mask", None) is not None
        else preset_affinity.get("mask"),
        "range": getattr(args, "cpu_range", None) if getattr(args, "cpu_range", None) is not None
        else preset_affinity.get("range"),
        "strict": getattr(args, "cpu_strict", None) if getattr(args, "cpu_strict", None) is not None
        else preset_affinity.get("strict"),
        "batch_mask": getattr(args, "cpu_mask_batch", None)
        if getattr(args, "cpu_mask_batch", None) is not None else preset_affinity.get("batch_mask"),
        "batch_range": getattr(args, "cpu_range_batch", None)
        if getattr(args, "cpu_range_batch", None) is not None else preset_affinity.get("batch_range"),
        "batch_strict": getattr(args, "cpu_strict_batch", None)
        if getattr(args, "cpu_strict_batch", None) is not None else preset_affinity.get("batch_strict"),
    })

    # When the user supplies a CPU mask/range without --threads, size threads to the
    # mask/range popcount so llama-server never oversubscribes its default thread count.
    if threads is None and ("mask" in affinity or "range" in affinity):
        pop = _affinity_popcount(affinity.get("mask"), affinity.get("range"))
        if pop:
            threads = pop
    if threads_batch is None and ("batch_mask" in affinity or "batch_range" in affinity):
        batch_pop = _affinity_popcount(affinity.get("batch_mask"), affinity.get("batch_range"))
        if batch_pop:
            threads_batch = batch_pop

    ubatch = _pick("ubatch", "ubatch")
    batch = _pick("batch", "batch")
    try:
        ubatch = 512 if ubatch is None else int(ubatch)
        batch = 2048 if batch is None else int(batch)
    except (TypeError, ValueError) as exc:
        raise CohercerError(f"--ubatch and --batch expect integers: {exc}") from exc
    if ubatch < 1:
        raise CohercerError(f"--ubatch expects a positive integer, got {ubatch!r}")
    if batch < 1:
        raise CohercerError(f"--batch expects a positive integer, got {batch!r}")

    flash_attn = str(_pick("flash_attn", "flash_attn") or "on").lower()
    if flash_attn not in ("on", "off", "auto"):
        raise CohercerError(f"--flash-attn expects on, off, or auto, got {flash_attn!r}")

    if no_xdna:
        xdna = False
    elif getattr(args, "xdna", None) is not None:
        xdna = bool(args.xdna)
    else:
        xdna = preset_xdna
    return {
        "threads": None if threads is None else int(threads),
        "threads_batch": None if threads_batch is None else int(threads_batch),
        "cpu_affinity": affinity,
        "ubatch": ubatch,
        "batch": batch,
        "flash_attn": flash_attn,
        "xdna": xdna,
    }


def _xdna_env_notices(
    load_xdna: bool,
    plan_env: dict[str, str],
    env: dict[str, str] | None = None,
) -> list[str]:
    """Explain inherited ggml-xdna environment that serve keeps, drops, or overrides."""
    current = dict(os.environ if env is None else env)
    if not load_xdna:
        inherited = [key for key in XDNA_ENV_KEYS if key in current]
        if not inherited:
            return []
        notes: list[str] = []
        if "GGML_BACKEND_PATH" in inherited:
            notes.append(
                f"ggml-xdna disabled: dropping inherited GGML_BACKEND_PATH={current['GGML_BACKEND_PATH']} "
                "from the llama-server environment so the backend is not loaded"
            )
        others = [key for key in inherited if key != "GGML_BACKEND_PATH"]
        if others:
            notes.append(
                "ggml-xdna disabled: dropping inherited " + ", ".join(others)
                + " from the llama-server environment"
            )
        return notes
    inherited_path = current.get("GGML_BACKEND_PATH")
    planned_path = plan_env.get("GGML_BACKEND_PATH")
    if inherited_path and planned_path and inherited_path != planned_path:
        return [f"overriding inherited GGML_BACKEND_PATH={inherited_path} with {planned_path}"]
    return []


def _is_sidecar_gguf(name: str) -> bool:
    """Return True for auxiliary GGUF sidecars (mmproj, mtp) that are not base models."""
    lower = name.lower()
    return lower.startswith(("mmproj", "mtp-", "mtp_"))


def _match_preset_from_filename(model_path: Path) -> dict[str, Any] | None:
    name_lower = model_path.name.lower()
    if _is_sidecar_gguf(model_path.name):
        return None
    if "qwen4-35b" in name_lower or "qwen4_35b" in name_lower:
        return PRESETS["qwen4-35b"]
    if "27b" in name_lower:
        return PRESETS["27b"]
    if "9b" in name_lower:
        return PRESETS["9b"]
    if "inkling" in name_lower:
        return PRESETS["inkling"]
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
            matches = sorted(
                m for m in d.glob(pat) if m.is_file() and not _is_sidecar_gguf(m.name)
            )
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
                    else read_mem_available_bytes()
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
            if chosen_preset is None:
                try:
                    arch = parse_gguf_metadata(p)["metadata"].get("general.architecture", "")
                    if arch in ("inkling2", "inkling2_loop"):
                        chosen_preset = PRESETS["inkling"]
                    elif arch == "qwen4exp":
                        chosen_preset = PRESETS["qwen4-35b"]
                except CohercerError:
                    pass
        return p, chosen_preset

    if chosen_preset is None:
        raise CohercerError(
            f"Specify --preset <auto|{'|'.join(PRESETS)}> or --model <path-to-gguf>"
        )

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


def read_mem_available_bytes(path: str | Path | None = None) -> int | None:
    """Return live MemAvailable in bytes from /proc/meminfo (injectable for tests)."""
    info = read_proc_meminfo() if path is None else read_proc_meminfo(path)
    return info.get("MemAvailable")


def probe_systemd_run() -> bool:
    """Return True when ``systemd-run --user --scope`` is available (injectable for tests)."""
    return bool(_load_sibling_module("launch_guard").systemd_run_available())


INHIBIT_WHAT = "sleep:idle:handle-lid-switch"


def probe_systemd_inhibit() -> bool:
    """Return True when ``systemd-inhibit`` is on PATH (pure PATH lookup, no subprocess)."""
    return shutil.which("systemd-inhibit") is not None


def build_inhibit_argv(argv: list[str], why: str) -> list[str]:
    """Prefix ``argv`` with a blocking systemd-inhibit sleep/idle/lid-switch lock."""
    return [
        "systemd-inhibit",
        f"--what={INHIBIT_WHAT}",
        "--mode=block",
        "--who=cohercer",
        f"--why={why}",
        *argv,
    ]


def find_amdgpu_drm_device(drm_root: str | Path = "/sys/class/drm") -> Path | None:
    """Find the amdgpu DRM card device sysfs directory (largest GTT pool if several)."""
    root = Path(drm_root)
    if not root.is_dir():
        return None
    best: Path | None = None
    best_total = -1
    for card in sorted(root.glob("card[0-9]*")):
        dev = card / "device"
        if not (dev / "mem_info_gtt_total").is_file():
            continue
        vendor = _read_text(dev / "vendor")
        if vendor is not None and vendor.lower() != "0x1002":
            continue
        total = _read_int(dev / "mem_info_gtt_total") or 0
        if total > best_total:
            best, best_total = dev, total
    return best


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


def _fmt_share(value: float | int | str) -> str:
    """Format a 0..1 cache CPU share for llama-server (``--moe-cache-cpu-share``)."""
    return f"{float(value):g}"


def _llama_env_truthy(value: "str | None") -> bool:
    """Match llama.cpp common_arg_utils::is_truthy for a flag env var.

    A void flag such as LLAMA_ARG_NO_HOST only takes effect for exactly
    ``on``/``enabled``/``true``/``1`` (case-sensitive, no trimming); ``0``,
    ``false`` and anything else leave it off.
    """
    return value in ("on", "enabled", "true", "1")


def _extra_has_flag(extra_args: list[str] | None, flag: str) -> bool:
    """True when passthrough args already carry ``flag`` (``--flag`` or ``--flag=value``)."""
    for token in extra_args or []:
        name = token.partition("=")[0]
        if not name.startswith("--"):
            continue
        if name.replace("_", "-") == flag.replace("_", "-"):
            return True
    return False


def _extra_has_any_flag(extra_args: list[str] | None, flags: tuple[str, ...] | list[str]) -> bool:
    """True when passthrough args carry any flag spelling from ``flags`` (short forms too)."""
    norm_flags = {f.replace("_", "-") if f.startswith("--") else f for f in flags}
    for token in extra_args or []:
        name = token.partition("=")[0]
        if name.startswith("--"):
            name = name.replace("_", "-")
        if name in norm_flags:
            return True
    return False


def _coerce_moe_cache_cpu_share(value: Any) -> float | None:
    """Validate ``--moe-cache-cpu-share``: 0.0..1.0 inclusive, or None."""
    if value is None:
        return None
    try:
        share = float(value)
    except (TypeError, ValueError) as exc:
        raise CohercerError(f"--moe-cache-cpu-share expects a number in 0..1, got {value!r}") from exc
    if not 0.0 <= share <= 1.0:
        raise CohercerError(f"--moe-cache-cpu-share expects a number in 0..1, got {value!r}")
    return share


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


def _read_or_skip_gguf_val(fh: Any, vtype: int, keep: bool, max_items: int = 64) -> Any:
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
        if elem_type in _GGUF_SCALAR_SIZES and (not keep or count > max_items):
            fh.seek(count * _GGUF_SCALAR_SIZES[elem_type], os.SEEK_CUR)
            return None
        if not keep or count > max_items:
            for _ in range(count):
                _read_or_skip_gguf_val(fh, elem_type, False)
            return None
        return [_read_or_skip_gguf_val(fh, elem_type, True) for _ in range(count)]
    raise GgufMetadataError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf_metadata(path: str | Path, with_tensors: bool = False) -> dict[str, Any]:
    """Read GGUF v2/v3 header metadata without loading tensor weights or large tokenizer arrays.

    With ``with_tensors=True`` the tensor info table is read too and returned as
    ``tensors``: name, dims, ggml type id/name and byte size (weights are never read).
    """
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
            max_items = 4096 if key.endswith(_GGUF_PER_LAYER_SUFFIXES) else 64
            val = _read_or_skip_gguf_val(fh, vtype, keep=keep, max_items=max_items)
            if keep and val is not None:
                metadata[key] = val

        tensors = _read_gguf_tensor_infos(fh, n_tensors, p) if with_tensors else None
        data_offset: int | None = None
        if tensors is not None:
            alignment = int(metadata.get("general.alignment", 32) or 32)
            data_offset = (fh.tell() + alignment - 1) // alignment * alignment
            for t in tensors:
                t["file_offset"] = data_offset + int(t["offset"])
                t["path"] = str(p)

    result: dict[str, Any] = {
        "path": str(p),
        "file_size_bytes": p.stat().st_size,
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "metadata": metadata,
    }
    if tensors is not None:
        result["data_offset"] = data_offset
        result["tensors"] = tensors
    return result


def ggml_tensor_nbytes(type_id: int, dims: list[int]) -> int:
    """Return the storage size of a ggml tensor (rows of ``dims[0]`` elements, block quantized)."""
    layout = GGML_TYPE_LAYOUT.get(type_id)
    if layout is None:
        raise GgufMetadataError(f"Unknown ggml tensor type id {type_id}; cannot size tensor")
    name, block, block_bytes = layout
    row = dims[0] if dims else 1
    if row % block != 0:
        raise GgufMetadataError(f"Tensor row length {row} is not a multiple of {name} block size {block}")
    return math.prod(dims[1:]) * (row // block) * block_bytes


def _read_gguf_tensor_infos(fh: Any, n_tensors: int, path: Path) -> list[dict[str, Any]]:
    if n_tensors > 1_000_000:
        raise GgufMetadataError(f"{path}: implausible GGUF tensor count: {n_tensors}")
    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        name = _read_gguf_str(fh)
        (n_dims,) = struct.unpack("<I", _read_exact(fh, 4))
        if n_dims > 4:
            raise GgufMetadataError(f"{path}: tensor {name!r} has implausible n_dims={n_dims}")
        dims = list(struct.unpack(f"<{n_dims}Q", _read_exact(fh, 8 * n_dims)))
        type_id, offset = struct.unpack("<IQ", _read_exact(fh, 12))
        nbytes = ggml_tensor_nbytes(type_id, dims)
        tensors.append({
            "name": name,
            "dims": dims,
            "type_id": type_id,
            "type": GGML_TYPE_LAYOUT[type_id][0],
            "nbytes": nbytes,
            "offset": offset,
        })
    return tensors


def read_gguf_model_tensors(path: str | Path) -> dict[str, Any]:
    """Header-only metadata + tensor table, merging ``-0000N-of-0000M.gguf`` split files."""
    p = Path(path)
    match = re.search(r"-(\d{5})-of-(\d{5})\.gguf$", p.name)
    if match is None:
        return parse_gguf_metadata(p, with_tensors=True)
    total = int(match.group(2))
    prefix = p.name[: match.start()]
    merged: dict[str, Any] | None = None
    for idx in range(1, total + 1):
        part = parse_gguf_metadata(p.with_name(f"{prefix}-{idx:05d}-of-{total:05d}.gguf"), with_tensors=True)
        if merged is None:
            merged = part
        else:
            merged["tensors"].extend(part["tensors"])
            merged["file_size_bytes"] += part["file_size_bytes"]
    if merged is None:
        raise GgufMetadataError(f"{p}: split GGUF declares zero parts")
    merged["path"] = str(p)
    return merged


# ---------------------------------------------------------------------------
# Context Budget Calculator
# ---------------------------------------------------------------------------
def _meta_scalar_int(meta: dict[str, Any], key: str, default: int) -> int:
    """Integer metadata value; per-layer arrays collapse to their maximum."""
    val = meta.get(key, default)
    if isinstance(val, list):
        return max((int(v) for v in val), default=default)
    return int(val)


def compute_ctx_budget(
    gguf_meta: dict[str, Any],
    ngl: int | None = None,
    kv_types: tuple[str, ...] = ("q8_0", "f16", "q4_0"),
    gtt_total_bytes: int | None = None,
    mem_total_bytes: int | None = None,
    file_size_bytes: int | None = None,
    tiers: tuple[int, ...] = DEFAULT_CTX_TIERS,
    mem_available_bytes: int | None = None,
    vulkan_host: bool = False,
    *,
    prompt_cache_bytes: int = 0,
    ctx_checkpoint_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact hybrid DeltaNet+GQA vs dense KV/state memory budgets across context tiers.

    ``vulkan_host`` models llama.cpp's default stock-Vulkan host buffer: without
    ``--no-host`` the weights of CPU-listed layers land in ``Vulkan_Host``, a
    pinned GTT buffer, so they count toward GTT instead of anonymous RAM.
    ``prompt_cache_bytes`` / ``ctx_checkpoint_bytes`` are the llama-server host
    prompt cache and its context checkpoints: anonymous RAM held for the whole
    server lifetime, charged to the UMA total in every tier.
    """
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
    head_count = _meta_scalar_int(meta, f"{arch}.attention.head_count", 32)
    head_count_kv = _meta_scalar_int(meta, f"{arch}.attention.head_count_kv", head_count)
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
    cpu_weights_bytes = max(fsize - gpu_weights_bytes, 0)
    gtt_weights_bytes = fsize if vulkan_host else gpu_weights_bytes
    gpu_layer_frac = (min(eff_ngl, block_count) / block_count) if block_count > 0 else 0.0
    overhead_bytes = 900 * _MIB

    gtt_guard_bytes = 512 * _MIB
    uma_guard_bytes = 2 * _GIB
    gtt_limit = (gtt_total_bytes - gtt_guard_bytes) if gtt_total_bytes is not None else None
    uma_limit = (mem_total_bytes - uma_guard_bytes) if mem_total_bytes is not None else None

    active_tiers = [t for t in tiers if t <= context_length]
    if not active_tiers and context_length > 0:
        active_tiers = [context_length]

    prompt_cache_bytes = max(int(prompt_cache_bytes), 0)
    ctx_checkpoint_bytes = max(int(ctx_checkpoint_bytes), 0)
    host_cache_bytes = prompt_cache_bytes + ctx_checkpoint_bytes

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
            gpu_gtt_bytes = gtt_weights_bytes + gpu_kv_state_bytes + overhead_bytes
            uma_total_bytes = (
                fsize + kv_total_bytes + fixed_state_bytes + overhead_bytes + host_cache_bytes
            )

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
                "gtt_weights_bytes": gtt_weights_bytes,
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
            "cpu_weights_bytes": cpu_weights_bytes,
            "gtt_weights_bytes": gtt_weights_bytes,
            "vulkan_host": bool(vulkan_host),
            "gpu_layer_fraction": round(gpu_layer_frac, 4),
            "overhead_bytes": overhead_bytes,
        },
        "host": {
            "gtt_total_bytes": gtt_total_bytes,
            "gtt_limit_bytes": gtt_limit,
            "mem_total_bytes": mem_total_bytes,
            "mem_available_bytes": mem_available_bytes,
            "uma_limit_bytes": uma_limit,
            "prompt_cache_bytes": prompt_cache_bytes,
            "ctx_checkpoint_bytes": ctx_checkpoint_bytes,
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
    vulkan_host: bool = False,
    *,
    prompt_cache_bytes: int = 0,
    ctx_checkpoint_bytes: int = 0,
) -> dict[str, Any]:
    """Verify live MemAvailable and GTT headroom before launching llama-server.

    ``vulkan_host`` counts the weights of CPU-listed layers as GTT for a stock
    Vulkan launch without ``--no-host`` (they land in the pinned Vulkan_Host
    buffer). Without it they are anonymous RAM, as with ``--no-host``.
    ``prompt_cache_bytes`` / ``ctx_checkpoint_bytes`` add llama-server's host
    prompt cache and context checkpoints to the UMA total that is checked here.
    """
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
        vulkan_host=vulkan_host,
        prompt_cache_bytes=prompt_cache_bytes,
        ctx_checkpoint_bytes=ctx_checkpoint_bytes,
    )
    tiers = budget["evaluations"][kv_type]["tiers"]
    if not tiers:
        raise CohercerError(f"Unable to evaluate memory budget for ctx={ctx}, kv_type={kv_type!r}")
    row = tiers[0]
    gpu_gtt_bytes = int(row["gpu_gtt_bytes"])
    uma_total_bytes = int(row["uma_total_bytes"])
    host_gtt_total = budget["host"]["gtt_total_bytes"]
    host_cache_bytes = int(prompt_cache_bytes) + int(ctx_checkpoint_bytes)

    gtt_limit = (host_gtt_total - 512 * _MIB) if host_gtt_total is not None else None
    if gtt_limit is not None and gpu_gtt_bytes > gtt_limit:
        host_hint = (
            " The CPU-side layers are counted in GTT because Vulkan_Host holds them; "
            "pass --no-host to llama-server (or drop --allow-vulkan-host) to keep them in RAM."
            if vulkan_host else ""
        )
        raise CohercerError(
            f"Preflight GTT check failed: estimated GPU GTT {_fmt_gib(gpu_gtt_bytes)} exceeds "
            f"usable GTT limit {_fmt_gib(gtt_limit)} (total {_fmt_gib(host_gtt_total)} - 512 MiB guard)."
            f"{host_hint} Lower --ngl, lower --ctx, switch KV cache (-ctk/-ctv q4_0), or pass --force to override."
        )

    uma_safe_limit = (mem_available_bytes - 768 * _MIB) if mem_available_bytes is not None else None
    if uma_safe_limit is not None and uma_total_bytes > uma_safe_limit:
        swap_hint = ""
        if swap_free_bytes is not None and swap_free_bytes >= 4 * _GIB:
            swap_hint = (
                f" SwapFree: {_fmt_gib(swap_free_bytes)} — pass --force to allow swapping idle desktop pages."
            )
        cache_hint = ""
        if host_cache_bytes > 0:
            cache_hint = (
                f" Of that, {_fmt_gib(host_cache_bytes)} is llama-server's host prompt cache plus "
                f"its context checkpoints (lower --cache-ram, or remove them with "
                f"--cache-ram 0 / --extra-arg=--ctx-checkpoints=0)."
            )
        raise CohercerError(
            f"Preflight OOM check failed: estimated UMA {_fmt_gib(uma_total_bytes)} exceeds "
            f"safe live MemAvailable headroom {_fmt_gib(uma_safe_limit)} "
            f"(free RAM {_fmt_gib(mem_available_bytes)} - 768 MiB guard).{cache_hint} "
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
        "vulkan_host": bool(vulkan_host),
        "gtt_total_bytes": host_gtt_total,
        "gtt_limit_bytes": gtt_limit,
        "uma_total_bytes": uma_total_bytes,
        "prompt_cache_bytes": int(prompt_cache_bytes),
        "ctx_checkpoint_bytes": int(ctx_checkpoint_bytes),
        "mem_available_bytes": mem_available_bytes,
        "swap_free_bytes": swap_free_bytes,
        "uma_safe_limit_bytes": uma_safe_limit,
    }


# ---------------------------------------------------------------------------
# MoE --n-cpu-moe Memory Preflight
# ---------------------------------------------------------------------------
def moe_expert_bytes_by_layer(tensors: list[dict[str, Any]]) -> dict[int, int]:
    """Map block index to the bytes that ``--n-cpu-moe`` would keep on the CPU for it."""
    out: dict[int, int] = {}
    for tensor in tensors:
        match = _MOE_EXPERT_TENSOR_RE.match(tensor["name"])
        if match:
            layer = int(match.group(1))
            out[layer] = out.get(layer, 0) + int(tensor["nbytes"])
    return out


def parse_cpu_moe_layers(spec: str, *, max_layer: int | None = None) -> frozenset[int]:
    """Parse a ``--cpu-moe-layers`` spec such as ``"10-21"`` or ``"3,5,10-12"``.

    Items are inclusive layer ranges or single zero-based block indices. The
    result is a de-duplicated set. ``max_layer`` is optional: when given, any
    layer above it raises ``CohercerError`` (an out-of-range set).

    Bounds are validated on the range endpoints before the layers are
    materialized, so ``"0-999999999"`` fails cheaply instead of exhausting
    memory. Callers that have not read the GGUF header yet (the serve path
    parses before metadata and validates later) get the
    ``CPU_MOE_LAYERS_MAX_EXPLICIT`` cardinality cap instead.
    """
    if spec is None:
        raise CohercerError('--cpu-moe-layers needs a spec like "10-21" or "3,5,10-12"')
    text = str(spec).strip()
    if not text:
        raise CohercerError("--cpu-moe-layers needs a non-empty spec")

    def _layer(token: str) -> int:
        token = token.strip()
        if not token or not token.isdigit():
            raise CohercerError(
                f"--cpu-moe-layers item {token or '<empty>'!r} in {spec!r} is not a layer index"
            )
        return int(token)

    intervals: list[tuple[int, int]] = []
    total = 0
    for raw in text.split(","):
        part = raw.strip()
        if not part:
            raise CohercerError(f"--cpu-moe-layers has an empty item in {spec!r}")
        if "-" in part:
            lo_text, _, hi_text = part.partition("-")
            lo, hi = _layer(lo_text), _layer(hi_text)
            if lo > hi:
                raise CohercerError(
                    f"--cpu-moe-layers range {part!r} in {spec!r} is descending"
                )
        else:
            lo = hi = _layer(part)
        if max_layer is not None and hi > max_layer:
            raise CohercerError(
                f"--cpu-moe-layers range {part!r} in {spec!r} is out of range: "
                f"the model has layers 0-{max_layer}"
            )
        if max_layer is None:
            # No model bound yet: refuse before expanding anything large.
            total += hi - lo + 1
            if total > CPU_MOE_LAYERS_MAX_EXPLICIT:
                raise CohercerError(
                    f"--cpu-moe-layers {spec!r} expands to more than "
                    f"{CPU_MOE_LAYERS_MAX_EXPLICIT} layers; give a smaller set"
                )
        intervals.append((lo, hi))

    layers: set[int] = set()
    for lo, hi in intervals:
        layers.update(range(lo, hi + 1))
    if not layers:
        raise CohercerError("--cpu-moe-layers needs at least one layer")
    return frozenset(layers)


def format_layer_ranges(layers: Any) -> str:
    """Render a layer set as a compact spec (``"3,5,10-12"``)."""
    nums = sorted({int(layer) for layer in layers})
    if not nums:
        return ""
    parts: list[str] = []
    start = prev = nums[0]
    for layer in nums[1:]:
        if layer == prev + 1:
            prev = layer
            continue
        parts.append(str(start) if start == prev else f"{start}-{prev}")
        start = prev = layer
    parts.append(str(start) if start == prev else f"{start}-{prev}")
    return ",".join(parts)


def cpu_moe_layers_regex(layers: Any) -> str:
    """Return the ``-ot`` regex that matches exactly ``layers``' expert weights.

    The pattern selects the routed expert weights of the listed blocks only,
    including upstream's ``*_chexps`` tensors. It does not match routers,
    expert norms, attention tensors, or any block outside the set.
    """
    nums = sorted({int(layer) for layer in layers})
    if not nums:
        raise CohercerError("--cpu-moe-layers needs at least one layer")
    alternation = "|".join(str(layer) for layer in nums)
    return (
        rf"^blk\.({alternation})\.ffn_(?:up|down|gate|gate_up)_(?:ch)?exps\.weight$"
    )


def probe_vulkan_nvfp4_scale(llama_server: str | Path | None) -> tuple[bool, str]:
    """Return (capable, reason) from the source tree that holds ``llama_server``.

    Looks only for the scale shader of the patched Vulkan backend; nothing is
    loaded or executed. An unknown tree counts as a stock build.
    """
    if llama_server is None:
        return False, "no llama-server found; assuming a stock Vulkan build"
    for parent in Path(llama_server).expanduser().resolve().parents:
        # The build directory mirrors ggml/src/ggml-vulkan, so look for the source file.
        if (parent / "ggml" / "src" / "ggml-vulkan" / "ggml-vulkan.cpp").is_file():
            if (parent / VULKAN_NVFP4_SCALE_MARKER).is_file():
                return True, f"{parent} has {VULKAN_NVFP4_SCALE_MARKER.name} (source check, build not inspected)"
            return False, f"{parent} lacks {VULKAN_NVFP4_SCALE_MARKER.name} (stock Vulkan build)"
    return False, f"no llama.cpp source tree above {llama_server}; assuming a stock Vulkan build"


def _moe_cache_flags_from_help(
    llama_server: str | Path | None,
    runner: Any = None,
) -> frozenset[str]:
    """Return the moe-cache flags ``llama-server --help`` lists (empty when none).

    Runs the binary once per path (no model is loaded) and caches the result. A
    missing binary, a non-zero exit or unreadable output counts as no support.
    ``runner`` is injectable for tests: ``runner(argv) -> (rc, stdout, stderr)``.
    """
    if llama_server is None:
        return frozenset()
    key = str(Path(llama_server).expanduser())
    cached = _MOE_CACHE_FLAG_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    rc, out, err = (runner or _run_bounded)([key, "--help"])
    text = (out or "") + "\n" + (err or "")
    found = frozenset(flag for flag in MOE_CACHE_FLAGS if flag in text) if rc == 0 else frozenset()
    _MOE_CACHE_FLAG_SUPPORT_CACHE[key] = found
    return found


def detect_moe_cache_flags(
    llama_server: str | Path | None,
    runner: Any = None,
) -> bool:
    """True when the resolved ``llama-server`` takes both upstream moe-cache flags."""
    return _moe_cache_flags_from_help(llama_server, runner) >= set(MOE_CACHE_FLAGS)


def _server_build_contains(llama_server: str | Path, needle: bytes) -> bool:
    """True when the built llama-server or its option-parsing libraries carry ``needle``.

    Shared builds keep the option table in libllama-common / libllama-server-impl
    beside the executable, so the executable alone does not contain flag spellings.
    """
    exe = Path(llama_server)
    candidates = [exe]
    for pattern in ("libllama-common.so*", "libllama-server-impl.so*", "libcommon.so*"):
        candidates.extend(sorted(exe.parent.glob(pattern)))
    return any(path.is_file() and _file_contains(path, needle) for path in candidates)


def _file_contains(path: str | Path, needle: bytes, chunk: int = 1 << 20) -> bool:
    """True when ``needle`` appears in the file; chunked so large binaries stay cheap."""
    overlap = max(len(needle) - 1, 0)
    tail = b""
    try:
        with open(path, "rb") as fh:
            while True:
                block = fh.read(chunk)
                if not block:
                    return False
                data = tail + block
                if needle in data:
                    return True
                tail = data[-overlap:] if overlap else b""
    except OSError:
        return False


def detect_cache_ram_flag(
    llama_server: str | Path | None,
    runner: Any = None,
) -> bool:
    """True when the llama.cpp tree behind ``llama-server`` implements ``--cache-ram``.

    Both trees in use here have the flag (``-cram``/``--cache-ram`` in
    ~/llama.cpp-qwen4 and ~/llama.cpp-inkling ``common/arg.cpp``), but it is
    only emitted for trees that have it, so an older checkout never receives an
    unknown argument. The tree is found the same way ``probe_vulkan_nvfp4_scale``
    finds the Vulkan sources: by walking up from the binary and reading
    ``common/arg.cpp``. A binary installed without sources falls back to a
    literal scan of the executable (llama.cpp compiles the flag spelling into
    it). Neither path spawns a process, so preflight and ``--dry-run`` stay
    side-effect free. ``runner`` is injectable for tests:
    ``runner(argv) -> (rc, stdout, stderr)`` is used instead when given.
    """
    if llama_server is None:
        return False
    key = str(Path(llama_server).expanduser())
    cached = _CACHE_RAM_FLAG_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached

    supported = False
    if runner is not None:
        rc, out, err = runner([key, "--help"])
        supported = rc == 0 and "--cache-ram" in ((out or "") + "\n" + (err or ""))
    else:
        source_found = False
        for parent in Path(key).resolve().parents:
            arg_cpp = parent / "common" / "arg.cpp"
            if not arg_cpp.is_file():
                continue
            source_found = True
            try:
                text = arg_cpp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                supported = False
            else:
                supported = "-cram" in text and "--cache-ram" in text
            break
        # The source tree can be newer than the selected binary (stale build);
        # the executable must carry the flag spelling too.
        if supported or not source_found:
            supported = _server_build_contains(key, b"--cache-ram")
    _CACHE_RAM_FLAG_SUPPORT_CACHE[key] = supported
    return supported


def effective_server_setting(
    flag_names: tuple[str, ...] | list[str],
    env_names: tuple[str, ...] | list[str],
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    cli_value: Any = None,
    preset_value: Any = None,
    *,
    has_value: bool = True,
) -> dict[str, Any]:
    """Compute the effective llama-server setting using upstream common/arg.cpp precedence.

    In upstream common/arg.cpp:
    - Env vars (LLAMA_ARG_*) are read first (lines 808-831; void flags check is_truthy at 813).
    - CLI argv is parsed left-to-right afterwards (lines 840-905), normalizing '_' to '-'
      for '--' flags (lines 847-849), overwriting earlier occurrences so the last argv
      value wins (line 857) and overriding any LLAMA_ARG_* env var (lines 863-865).

    Therefore: ``extra_args`` (last matching flag at the tail of argv) > ``cli_value``
    (cohercer CLI flag emitted to argv) > ``preset_value`` (preset value emitted to argv)
    > ``env`` (LLAMA_ARG_*).
    """
    norm_flags = {f.replace("_", "-") if f.startswith("--") else f for f in flag_names}
    tokens = list(extra_args or ())
    extra_found = False
    extra_val: Any = None
    for idx, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm not in norm_flags:
            continue
        extra_found = True
        if not has_value:
            extra_val = True
        elif eq:
            extra_val = inline
        elif idx + 1 < len(tokens):
            extra_val = tokens[idx + 1]
        else:
            raise CohercerError(f"{flag} requires a value")

    if extra_found:
        return {"value": extra_val, "source": "extra_arg"}
    if cli_value is not None:
        return {"value": cli_value, "source": "cli"}
    if preset_value is not None:
        return {"value": preset_value, "source": "preset"}

    env_map = env or {}
    for env_name in env_names:
        raw = env_map.get(env_name)
        if raw is None:
            continue
        stripped = str(raw).strip()
        if not stripped:
            continue
        if not has_value:
            if stripped.lower() in _TRUTHY_ENV:
                return {"value": True, "source": "env"}
            continue
        return {"value": stripped, "source": "env"}

    return {"value": None, "source": "default"}


def resolve_moe_cache(
    preset: dict[str, Any] | None,
    cli_mib: int | None,
    cli_share: float | None,
    *,
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int, float | None]:
    """Resolve ``moe_cache_mib``/``moe_cache_cpu_share`` with upstream argv > env precedence."""
    preset = preset or {}
    env_map = os.environ if env is None else env
    preset_mib = preset.get("moe_cache_mib")
    mib_setting = effective_server_setting(
        ("--moe-cache-mib",),
        ("LLAMA_ARG_MOE_CACHE_MIB",),
        extra_args=extra_args,
        env=env_map,
        cli_value=cli_mib,
        # Preset moe_cache_mib=0 is not emitted to argv, so it must not mask LLAMA_ARG_MOE_CACHE_MIB.
        preset_value=preset_mib if preset_mib else None,
    )
    raw_mib = mib_setting["value"]
    try:
        moe_cache_mib = int(raw_mib) if raw_mib is not None else 0
    except (TypeError, ValueError) as exc:
        raise CohercerError(f"--moe-cache-mib expects an integer, got {raw_mib!r}") from exc
    if moe_cache_mib < 0:
        raise CohercerError(f"--moe-cache-mib needs a non-negative integer, got {moe_cache_mib}")

    share_setting = effective_server_setting(
        ("--moe-cache-cpu-share",),
        ("LLAMA_ARG_MOE_CACHE_CPU_SHARE",),
        extra_args=extra_args,
        env=env_map,
        cli_value=cli_share,
        preset_value=preset.get("moe_cache_cpu_share"),
    )
    share = _coerce_moe_cache_cpu_share(share_setting["value"])
    return moe_cache_mib, share


class CacheRamPlan(NamedTuple):
    """Resolved llama-server host prompt-cache budget (``--cache-ram``)."""

    mib: int | None
    source: str
    emit: bool

    @property
    def bytes(self) -> int:
        """Anonymous RAM the prompt cache may hold (0 when the tree lacks the flag)."""
        return 0 if self.mib is None else max(int(self.mib), 0) * _MIB


def resolve_cache_ram(
    preset: dict[str, Any] | None,
    cli_mib: int | None,
    *,
    llama_server: str | Path | None,
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    runner: Any = None,
) -> CacheRamPlan:
    """Resolve the prompt-cache size and whether cohercer must emit ``--cache-ram``.

    Upstream defaults to 8192 MiB (``~/llama.cpp-qwen4 common/common.h:664-666``),
    which is what OOM-killed the qwen4 launch, so every capable tree gets an
    explicit budget: preset ``cache_ram_mib``, else ``CACHE_RAM_DEFAULT_MIB``.

    A passthrough ``-cram``/``--cache-ram`` or ``LLAMA_ARG_CACHE_RAM`` is the
    user's own setting: it is not duplicated in argv, but its value is still
    charged to the memory budget. A cohercer ``--cache-ram`` is emitted and
    overrides the environment, exactly like the other cohercer serve flags.
    """
    env_map = os.environ if env is None else env
    extra_tokens = list(extra_args or [])
    supported = detect_cache_ram_flag(llama_server, runner)

    raw: Any = None
    source = "default"
    if _extra_has_any_flag(extra_tokens, CACHE_RAM_FLAGS):
        raw = _last_flag_value(extra_tokens, CACHE_RAM_FLAGS, None)
        source = "extra_arg"
    elif cli_mib is not None:
        raw, source = cli_mib, "cli"
    elif str(env_map.get(CACHE_RAM_ENV, "") or "").strip():
        raw, source = str(env_map[CACHE_RAM_ENV]).strip(), "env"
    elif not supported:
        return CacheRamPlan(None, "unsupported", False)
    else:
        preset_value = (preset or {}).get("cache_ram_mib")
        if preset_value is not None:
            raw, source = preset_value, "preset"
        else:
            raw = CACHE_RAM_DEFAULT_MIB

    try:
        mib = int(raw)
    except (TypeError, ValueError) as exc:
        raise CohercerError(f"--cache-ram expects an integer number of MiB, got {raw!r}") from exc
    if mib < 0:
        raise CohercerError(
            "--cache-ram -1 (no limit) cannot be budgeted: an unbounded host prompt cache "
            "is what this guard exists to prevent. Pass a MiB limit (0 disables the cache)."
        )
    return CacheRamPlan(mib, source, emit=supported and source in ("cli", "preset", "default"))


def resolve_ctx_checkpoints(
    preset: dict[str, Any] | None,
    *,
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    """Effective ``--ctx-checkpoints`` count (upstream default 32 per slot).

    Checkpoints are created regardless of slot persistence and of the cohercer
    CLI, so the count is resolved from passthrough, the preset and
    ``LLAMA_ARG_CTX_CHECKPOINTS`` even though cohercer only emits the flag for
    ``--slot-dir`` launches.
    """
    env_map = os.environ if env is None else env
    setting = effective_server_setting(
        CTX_CHECKPOINT_FLAGS,
        (CTX_CHECKPOINT_ENV,),
        extra_args=extra_args,
        env=env_map,
        preset_value=(preset or {}).get("ctx_checkpoints"),
    )
    raw = setting["value"]
    if raw is None:
        return CTX_CHECKPOINTS_DEFAULT
    try:
        count = int(raw)
    except (TypeError, ValueError) as exc:
        raise CohercerError(f"--ctx-checkpoints expects an integer, got {raw!r}") from exc
    if count < 0:
        raise CohercerError(f"--ctx-checkpoints needs a non-negative integer, got {count}")
    return count


def estimate_ctx_checkpoint_bytes(
    gguf_meta: dict[str, Any],
    kv_type: str = "q8_0",
    *,
    swa_full: bool = False,
    spec_n_max: int = 0,
) -> int:
    """Bytes one context checkpoint holds, or the documented fallback constant.

    Sized from the GGUF header via ``hybrid_kv.estimate_checkpoint`` (recurrent
    state + SWA window K/V). A header that names such state but cannot be sized
    falls back to ``CTX_CHECKPOINT_FALLBACK_BYTES`` rather than budgeting zero.
    """
    hybrid_kv = _load_sibling_module("hybrid_kv")
    try:
        est = hybrid_kv.estimate_checkpoint(
            gguf_meta, kv_type, swa_full=swa_full, spec_n_max=spec_n_max
        )
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        return CTX_CHECKPOINT_FALLBACK_BYTES
    return max(int(est.get("total_bytes", 0)), 0)


def ctx_checkpoint_budget(
    model_path: str | Path | None,
    kv_type: str,
    count: int,
    *,
    swa_full: bool = False,
    spec_n_max: int = 0,
) -> tuple[int, int]:
    """Return (bytes per checkpoint, total bytes for ``count`` checkpoints).

    Unreadable headers estimate 0: the dense/MoE preflights that need the
    number already read the same header and fail or fall back there.
    """
    if count <= 0 or model_path is None or not Path(model_path).is_file():
        return 0, 0
    try:
        meta = parse_gguf_metadata(model_path)
    except CohercerError:
        return 0, 0
    each = estimate_ctx_checkpoint_bytes(meta, kv_type, swa_full=swa_full, spec_n_max=spec_n_max)
    return each, each * int(count)


MTP_SPEC_TYPE: str = "draft-mtp"
# Upstream common_params_speculative_draft::n_max defaults to 3
# (common/common.h:346); --spec-draft-n-max only overrides it.
MTP_SPEC_DRAFT_N_MAX_DEFAULT: int = 3


class MtpPlan(NamedTuple):
    """Resolved WP-L1a MTP settings shared by preflight and server argv."""

    enabled: bool
    n_max: int
    spec_types: tuple[str, ...]

    @property
    def load_mtp(self) -> bool:
        """True when llama-server will load the MTP block (common.cpp:1727)."""
        return self.enabled or MTP_SPEC_TYPE in self.spec_types

    @property
    def emit_spec_type(self) -> bool:
        """True when ``--spec-type draft-mtp`` must be added to argv.

        ``--spec-type`` appends to ``params.speculative.types`` upstream
        (common/arg.cpp:4357-4365), so a passthrough type list that omits
        ``draft-mtp`` would leave MTP unloaded even though ``--mtp`` was asked
        for.  Appending is enough; a list that already carries it is kept as is.
        """
        return self.enabled and MTP_SPEC_TYPE not in self.spec_types


def effective_spec_types(
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, ...]:
    """Effective ``--spec-type`` list, mirroring upstream accumulation.

    Upstream applies ``LLAMA_ARG_SPEC_TYPE`` first and then appends every
    ``--spec-type`` occurrence, splitting each value on commas
    (common/arg.cpp:798-831, 4357-4365).  Types are not deduplicated upstream;
    this helper keeps the first occurrence only so membership checks are stable.
    """
    raw_values: list[str] = []
    env_raw = (env or {}).get("LLAMA_ARG_SPEC_TYPE")
    if env_raw is not None:
        raw_values.append(str(env_raw))

    tokens = list(extra_args or ())
    for idx, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm != "--spec-type":
            continue
        if eq:
            raw_values.append(inline)
        elif idx + 1 < len(tokens):
            raw_values.append(tokens[idx + 1])
        else:
            raise CohercerError("--spec-type requires a value")

    types: list[str] = []
    for value in raw_values:
        for part in value.split(","):
            name = part.strip()
            if name and name not in types:
                types.append(name)
    return tuple(types)


def resolve_mtp_settings(
    preset: dict[str, Any] | None,
    cli_mtp: bool | None,
    cli_n_max: int | None,
    *,
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> MtpPlan:
    """Resolve WP-L1a ``--mtp`` / ``--spec-draft-n-max K``.

    ``mtp_experts_cpu`` is off on every built-in preset, so MTP stays inert
    unless the preset or ``--mtp`` turns it on.  ``K`` follows llama-server's
    own precedence (extra args > cohercer CLI > preset > LLAMA_ARG_* env >
    upstream default 3) so preflight sizes exactly what the server will run.
    """
    preset_enabled = bool(preset.get("mtp_experts_cpu")) if preset else False
    enabled = bool(cli_mtp) or preset_enabled
    k_setting = effective_server_setting(
        ("--spec-draft-n-max",),
        ("LLAMA_ARG_SPEC_DRAFT_N_MAX",),
        extra_args=extra_args,
        env=env,
        cli_value=cli_n_max,
    )
    raw_n_max = k_setting["value"]
    if raw_n_max is None:
        n_max = MTP_SPEC_DRAFT_N_MAX_DEFAULT
    else:
        try:
            n_max = int(raw_n_max)
        except (TypeError, ValueError) as exc:
            raise CohercerError(
                f"--spec-draft-n-max expects an integer, got {raw_n_max!r}"
            ) from exc
        # Upstream rejects only negative values (common/arg.cpp:4223-4231).
        if n_max < 0:
            raise CohercerError(f"--spec-draft-n-max needs a non-negative integer, got {n_max}")
    return MtpPlan(
        enabled=enabled,
        n_max=n_max,
        spec_types=effective_spec_types(extra_args, env),
    )


NGRAM_SPEC_TYPE: str = "ngram-mod"
# Run 20 (docs/results/2026-12-13/20-L2b-real-trace): llama-server's own
# --spec-default values (common/arg.cpp:4851-4853), measured at 1.21x aggregate
# decode on a real agent trace.
NGRAM_SPEC_N_MATCH: int = 24
NGRAM_SPEC_N_MIN: int = 48
NGRAM_SPEC_N_MAX: int = 64
NGRAM_SPEC_N_MATCH_FLAG = "--spec-ngram-mod-n-match"
NGRAM_SPEC_N_MIN_FLAG = "--spec-ngram-mod-n-min"
NGRAM_SPEC_N_MAX_FLAG = "--spec-ngram-mod-n-max"
# common_speculative_impl_ngram_mod builds one common_ngram_mod with 4 Mi
# int32 entries (common/speculative.cpp:2584, common/ngram-mod.h entry_t),
# one table per server whatever the slot count: 16 MiB of anonymous RAM.
NGRAM_MOD_POOL_BYTES: int = 4 * 1024 * 1024 * 4


class NgramSpecPlan(NamedTuple):
    """Resolved n-gram speculation settings shared by preflight, guard and argv."""

    enabled: bool          # ngram-mod will run (cohercer-enabled or user passthrough)
    source: str            # preset | cli | passthrough | off-cli | mtp | user-spec | unsupported | none
    supported: bool
    emit_args: tuple[str, ...]   # exact tokens appended to the llama-server argv
    n_match: int
    n_min: int
    n_max: int
    user_spec_flags: tuple[str, ...]
    notice: str | None

    @property
    def pool_bytes(self) -> int:
        """Anonymous RAM of the ngram-mod hash table (0 when not running)."""
        return NGRAM_MOD_POOL_BYTES if self.enabled else 0


def detect_ngram_spec_support(
    llama_server: str | Path | None,
    runner: Any = None,
) -> bool:
    """True when the llama.cpp tree/build behind ``llama-server`` has ``--spec-ngram-mod-*``.

    Same method as :func:`detect_cache_ram_flag`: read ``common/arg.cpp`` from
    the tree above the binary, then require the flag spelling in the built
    executable or its option libraries (a source tree newer than a stale build
    must not count). Without sources only the build is scanned. No process is
    spawned unless ``runner(argv) -> (rc, stdout, stderr)`` is injected.
    """
    if llama_server is None:
        return False
    key = str(Path(llama_server).expanduser())
    cached = _NGRAM_SPEC_SUPPORT_CACHE.get(key)
    if cached is not None:
        return cached
    needle = NGRAM_SPEC_N_MATCH_FLAG
    supported = False
    if runner is not None:
        rc, out, err = runner([key, "--help"])
        supported = rc == 0 and needle in ((out or "") + "\n" + (err or ""))
    else:
        source_found = False
        for parent in Path(key).resolve().parents:
            arg_cpp = parent / "common" / "arg.cpp"
            if not arg_cpp.is_file():
                continue
            source_found = True
            try:
                text = arg_cpp.read_text(encoding="utf-8", errors="replace")
            except OSError:
                supported = False
            else:
                supported = needle in text
            break
        if supported or not source_found:
            supported = _server_build_contains(key, needle.encode())
    _NGRAM_SPEC_SUPPORT_CACHE[key] = supported
    return supported


def _user_spec_flags(
    extra_args: list[str] | None,
    env: Mapping[str, str] | None,
) -> tuple[str, ...]:
    """Speculation flags/env the user already supplied (``--spec-*``, ``LLAMA_ARG_SPEC_*``)."""
    found: list[str] = []
    for token in extra_args or []:
        name = token.partition("=")[0]
        if name.startswith("--"):
            name = name.replace("_", "-")
        if name.startswith("--spec-") and name not in found:
            found.append(name)
    for key in sorted(env or {}):
        if key.startswith("LLAMA_ARG_SPEC") and str((env or {})[key]).strip() and key not in found:
            found.append(key)
    return tuple(found)


def resolve_ngram_spec(
    preset: dict[str, Any] | None,
    cli_ngram: bool | None,
    cli_mtp: bool | None,
    *,
    llama_server: str | Path | None,
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    runner: Any = None,
) -> NgramSpecPlan:
    """Resolve ``--ngram-spec`` / ``--no-ngram-spec`` / preset ``ngram_spec``.

    * Default on only where the preset says so (no shipped preset: qwen4-35b was
      reverted to off, row 24); ``--ngram-spec`` is the explicit opt-in.
    * Mutually exclusive with MTP (``--mtp``, preset ``mtp_experts_cpu`` or a
      passthrough ``draft-mtp`` type): asking for both explicitly is an error;
      an explicit MTP request turns the preset default off with a notice.
    * Any user ``--spec-*`` argument or ``LLAMA_ARG_SPEC*`` variable wins:
      llama-server accumulates ``--spec-type``, so adding ours would run both.
      The preset default then stays off; an explicit ``--ngram-spec`` adds only
      what the user left out (never a duplicate flag).
    * An unsupported build skips the default with a notice; an explicit
      ``--ngram-spec`` on one is an error.
    """
    env_map = os.environ if env is None else env
    extra_tokens = list(extra_args or [])
    types = effective_spec_types(extra_tokens, env_map)
    user_flags = _user_spec_flags(extra_tokens, env_map)
    mtp_active = bool(cli_mtp) or bool(preset and preset.get("mtp_experts_cpu")) or MTP_SPEC_TYPE in types
    # --spec-default already selects ngram-mod and its 24/48/64 parameters.
    spec_default = "--spec-default" in user_flags
    user_ngram = NGRAM_SPEC_TYPE in types or spec_default
    if user_ngram and mtp_active:
        # Passthrough such as --spec-type=ngram-mod,draft-mtp would run both.
        raise CohercerError(
            "n-gram speculation (--spec-type ngram-mod / --spec-default) and MTP "
            "(--mtp, a preset mtp_experts_cpu, or --spec-type draft-mtp) are mutually "
            "exclusive: pick one speculation mode."
        )

    def _setting(flag: str, default: int) -> int:
        value = _last_flag_value(extra_tokens, (flag,), "")
        if value == "":
            return default
        try:
            return int(value)
        except ValueError as exc:
            raise CohercerError(f"{flag} expects an integer, got {value!r}") from exc

    n_match = _setting(NGRAM_SPEC_N_MATCH_FLAG, NGRAM_SPEC_N_MATCH)
    n_min = _setting(NGRAM_SPEC_N_MIN_FLAG, NGRAM_SPEC_N_MIN)
    n_max = _setting(NGRAM_SPEC_N_MAX_FLAG, NGRAM_SPEC_N_MAX)

    def _plan(enabled: bool, source: str, supported: bool, emit: tuple[str, ...], notice: str | None) -> NgramSpecPlan:
        return NgramSpecPlan(enabled, source, supported, emit, n_match, n_min, n_max, user_flags, notice)

    if cli_ngram is True:
        if mtp_active:
            raise CohercerError(
                "--ngram-spec and MTP (--mtp, a preset mtp_experts_cpu, or --spec-type draft-mtp) "
                "are mutually exclusive: pick one speculation mode."
            )
        source = "cli"
    elif cli_ngram is False:
        return _plan(user_ngram, "off-cli", True, (),
                     "--no-ngram-spec: cohercer adds no n-gram speculation flags.")
    elif preset and preset.get("ngram_spec"):
        if mtp_active:
            return _plan(user_ngram, "mtp", True, (),
                         "n-gram speculation (preset default) is off because MTP is requested; "
                         "the two are mutually exclusive.")
        if user_flags:
            return _plan(user_ngram, "user-spec", True, (),
                         "n-gram speculation (preset default) is off: your speculation arguments "
                         f"({', '.join(user_flags)}) win and cohercer adds no --spec-* flags.")
        source = "preset"
    else:
        return _plan(user_ngram, "none", True, (), None)

    supported = detect_ngram_spec_support(llama_server, runner)
    if not supported:
        if source == "cli":
            raise CohercerError(
                f"--ngram-spec: {llama_server} does not implement {NGRAM_SPEC_N_MATCH_FLAG} "
                "(n-gram speculation needs a newer llama.cpp build)."
            )
        return _plan(user_ngram, "unsupported", False, (),
                     f"n-gram speculation skipped: this llama-server build lacks {NGRAM_SPEC_N_MATCH_FLAG}.")
    emit: list[str] = []
    if not user_ngram:
        emit += ["--spec-type", NGRAM_SPEC_TYPE]
    for flag, value in (
        (NGRAM_SPEC_N_MATCH_FLAG, NGRAM_SPEC_N_MATCH),
        (NGRAM_SPEC_N_MIN_FLAG, NGRAM_SPEC_N_MIN),
        (NGRAM_SPEC_N_MAX_FLAG, NGRAM_SPEC_N_MAX),
    ):
        if not spec_default and not _extra_has_flag(extra_tokens, flag):
            emit += [flag, str(value)]
    return _plan(True, source, True, tuple(emit), None)


def mtp_expert_pattern(layer: int) -> str:
    """Regex for the MTP block's expert tensors.

    Mirrors upstream ``llm_ffn_block_regex`` over ``LLM_FFN_EXPS_REGEX``
    (common/common.h:1296-1300), whose FFN alternation accepts the channelized
    ``*_chexps`` spelling as well as ``*_exps``.  ``std::regex_search`` is used
    upstream (src/llama-model-loader.cpp:1392-1393), so a substring match is
    enough, but the block index stays anchored to the exact layer.
    """
    return f"blk\\.{int(layer)}\\.ffn_(up|down|gate|gate_up)_(ch|)exps"


def mtp_expert_override(layer: int) -> str:
    """``-ot`` value that keeps the MTP block's experts on the CPU."""
    return f"{mtp_expert_pattern(layer)}=CPU"


def resolve_mtp_kv_type(
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Effective KV type of the MTP draft context.

    llama.cpp sizes the draft context from ``speculative.draft.cache_type_k/v``
    (default F16, ``common/common.h:344-345``), *not* from ``-ctk/-ctv``.  Both
    draft flags and their ``LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_*`` env vars are
    honoured; the wider type is used, mirroring the trunk estimate.
    """
    env_map = os.environ if env is None else env
    tokens = list(extra_args or [])
    types = (
        _last_flag_value(
            tokens, ("--spec-draft-type-k", "-ctkd", "--cache-type-k-draft"),
            env_map.get("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_K", "f16"),
        ),
        _last_flag_value(
            tokens, ("--spec-draft-type-v", "-ctvd", "--cache-type-v-draft"),
            env_map.get("LLAMA_ARG_SPEC_DRAFT_CACHE_TYPE_V", "f16"),
        ),
    )
    wider = max(types, key=lambda name: KV_BPE.get(name, KV_BPE["f16"]))
    if wider not in KV_BPE:
        print(f"warning: MTP draft KV type {wider!r} is sized as f16.", file=sys.stderr)
        return "f16"
    return wider


def require_moe_cache_flags(
    llama_server: str | Path | None,
    moe_cache_mib: int,
    *,
    preset: dict[str, Any] | None = None,
    cpu_share: float | None = None,
    detector: Any = None,
) -> None:
    """Refuse a cache request when the resolved llama-server lacks the upstream flags.

    The ``--moe-cache-mib`` flag is required whenever a cache is asked for; the
    ``--moe-cache-cpu-share`` flag only when a share would be emitted.
    """
    if moe_cache_mib <= 0:
        return
    probe = detector or _moe_cache_flags_from_help
    found = probe(llama_server)
    needed = ["--moe-cache-mib"] if cpu_share is None else ["--moe-cache-mib", "--moe-cache-cpu-share"]
    missing = [flag for flag in needed if flag not in found]
    if not missing:
        return
    tree = (preset or {}).get("llama_tree") or (preset or {}).get("name") or "resolved"
    name = Path(llama_server).name if llama_server is not None else "llama-server"
    raise CohercerError(
        f"--moe-cache-mib {moe_cache_mib} needs {'/'.join(missing)}, but {name} --help does not "
        f"list it: the {tree} llama.cpp tree lacks the upstream moe-cache "
        "(the inkling tree has no such flag). Use the qwen4 tree (~/llama.cpp-qwen4) or pass "
        "--moe-cache-mib 0."
    )


def xdna_backend_active(backend_so: Path | None) -> bool:
    """True when ``serve`` will register ggml-xdna: the plugin exists and is not disabled."""
    return (
        backend_so is not None
        and backend_so.is_file()
        and os.environ.get("GGML_XDNA_DISABLE", "").strip() != "1"
    )


def _i_gpu_start(n_slots: int, ngl: int | None) -> int:
    """First cache slot on the GPU (llama.cpp: ``max(n_layer_all + 1 - ngl, 0)``)."""
    if ngl is None or ngl < 0:
        return 0
    return max(n_slots + 1 - ngl, 0)


def place_moe_tensors(
    tensors: list[dict[str, Any]],
    n_cpu_moe: int,
    *,
    n_slots: int,
    ngl: int | None = None,
    vulkan_nvfp4_scale: bool = False,
    mmap: bool = False,
    no_host: bool = False,
    xdna_types: frozenset[str] | None = None,
) -> dict[str, int]:
    """Model buffer bytes per type (``vulkan0``, ``vulkan_host``, ``xdna_host``, ``cpu``).

    Mirrors llama.cpp weight buffer selection on a single Vulkan iGPU: a CPU-list
    tensor (input layer, non-offloaded layer, ``--n-cpu-moe`` expert) goes to the
    first of XDNA_Host (RAM; only when ``xdna_types`` is given, for matmul weights
    of those types), Vulkan_Host (pinned GTT) and CPU that can use it.
    A stock Vulkan backend cannot use NVFP4 weights that carry a ``.scale``.
    With mmap, llama.cpp replaces the Vulkan host buffer with the CPU buffer.
    """
    scaled = {t["name"][: -len(".scale")] for t in tensors if t["name"].endswith(".scale")}
    unsupported: set[str] = set()
    if not vulkan_nvfp4_scale:
        for t in tensors:
            stem, _, suffix = t["name"].rpartition(".")
            if suffix == "weight" and stem in scaled and t.get("type") == "nvfp4":
                unsupported.add(stem)

    first_gpu = _i_gpu_start(n_slots, ngl)
    out = {"vulkan0": 0, "vulkan_host": 0, "xdna_host": 0, "cpu": 0}
    for t in tensors:
        name = t["name"]
        block = re.match(r"^blk\.(\d+)\.", name)
        if block:
            cpu_list = int(block.group(1)) < first_gpu
            if _MOE_EXPERT_TENSOR_RE.match(name) and int(block.group(1)) < n_cpu_moe:
                cpu_list = True
        elif name.startswith("token_embd"):
            cpu_list = True
        else:
            cpu_list = n_slots < first_gpu
        if name.rpartition(".")[0] in unsupported:
            dest = "cpu"
        elif (
            cpu_list and xdna_types and t.get("type") in xdna_types
            and name.endswith(".weight") and not name.startswith("token_embd")
        ):
            dest = "xdna_host"
        elif cpu_list:
            dest = "cpu" if mmap or no_host else "vulkan_host"
        else:
            dest = "vulkan0"
        out[dest] += int(t["nbytes"])
    return out


def compute_kv_cache_bytes(
    meta: dict[str, Any],
    ctx: int,
    kv_type: str,
    parallel: int = 1,
    swa_full: bool = False,
    ubatch: int = 512,
    kv_unified: bool = False,
    ngl: int | None = None,
) -> dict[str, Any]:
    """KV cache size: cells x streams x n_head_kv x (key_length + value_length) x bytes per element.

    Cell counts follow llama.cpp: one shared stream when unified, else one stream
    per sequence of ``ctx / parallel`` cells (both padded to 256). Sliding-window
    layers hold ``pad(min(cells, window x sequences_per_stream + ubatch), 256)``.
    ``inkling2_loop`` allocates one cache slot per layer *visit*, so its looped
    core layers hold one KV cache per pass. Slots below the ``ngl`` boundary stay
    in CPU RAM (``cpu_bytes``).
    """
    if kv_type not in KV_BPE:
        raise CohercerError(f"Unsupported kv_type {kv_type!r}; expected one of {tuple(KV_BPE)}")
    arch = str(meta.get("general.architecture", "llama"))
    n_layers = int(meta.get(f"{arch}.block_count", 0) or 0)
    if n_layers <= 0:
        raise GgufMetadataError(f"GGUF metadata lacks a positive {arch}.block_count")

    slots = list(range(n_layers))
    if arch == "inkling2_loop":
        start = int(meta.get(f"{arch}.loop.start", 0) or 0)
        end = int(meta.get(f"{arch}.loop.end", 0) or 0)
        passes = int(meta.get(f"{arch}.loop.count", 1) or 1)
        if 0 <= start < end <= n_layers:
            slots.extend(list(range(start, end)) * max(passes - 1, 0))

    def _layer_value(key: str, layer: int, default: int) -> int:
        val = meta.get(f"{arch}.{key}", default)
        if isinstance(val, list):
            if layer >= len(val):
                raise GgufMetadataError(f"{arch}.{key} has {len(val)} entries, need layer {layer}")
            return int(val[layer])
        return int(val)

    embd = int(meta.get(f"{arch}.embedding_length", 0) or 0)
    sliding_window = meta.get(f"{arch}.attention.sliding_window", 0)
    sliding_window = int(sliding_window) if isinstance(sliding_window, int) else 0
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")

    def _pad(value: int) -> int:
        return (value + 255) // 256 * 256

    n_seq = max(parallel, 1)
    streams = 1 if kv_unified else n_seq
    base_cells = _pad(ctx) if kv_unified else _pad(_pad(ctx) // n_seq)
    swa_cells = base_cells
    if not swa_full:
        window_cells = sliding_window * (n_seq if kv_unified else 1) + ubatch
        swa_cells = _pad(min(base_cells, window_cells))
    first_gpu = _i_gpu_start(len(slots), ngl)

    full_total = swa_total = cpu_total = 0.0
    n_swa_slots = 0
    for slot, layer in enumerate(slots):
        heads = _layer_value("attention.head_count", layer, 0)
        heads_kv = _layer_value("attention.head_count_kv", layer, heads)
        head_dim = embd // heads if heads > 0 else 128
        key_len = _layer_value("attention.key_length", layer, head_dim)
        value_len = _layer_value("attention.value_length", layer, key_len)
        cells = base_cells
        # Without an explicit per-layer pattern, assume full-context KV (conservative).
        is_swa = (
            not swa_full
            and sliding_window > 0
            and isinstance(pattern, list)
            and layer < len(pattern)
            and bool(pattern[layer])
        )
        if is_swa:
            n_swa_slots += 1
            key_len = _layer_value("attention.key_length_swa", layer, key_len)
            value_len = _layer_value("attention.value_length_swa", layer, value_len)
            cells = swa_cells
        size = cells * streams * heads_kv * (key_len + value_len) * KV_BPE[kv_type]
        if is_swa:
            swa_total += size
        else:
            full_total += size
        if slot < first_gpu:
            cpu_total += size

    return {
        "bytes": int(math.ceil(full_total + swa_total)),
        "full_bytes": int(math.ceil(full_total)),
        "swa_bytes": int(math.ceil(swa_total)),
        "cpu_bytes": int(math.ceil(cpu_total)),
        "slots": len(slots),
        "full_slots": len(slots) - n_swa_slots,
        "swa_slots": n_swa_slots,
        "full_tokens": base_cells * streams,
        "swa_tokens": swa_cells * streams if n_swa_slots else 0,
    }


def compute_moe_preflight(
    gguf: dict[str, Any],
    ctx: int,
    kv_type: str,
    gtt_free_bytes: int | None,
    mem_available_bytes: int | None,
    explicit_n: int | None = None,
    parallel: int = 1,
    swa_full: bool = False,
    *,
    ngl: int | None = None,
    ubatch: int = 512,
    batch: int = 2048,
    kv_unified: bool = False,
    vulkan_nvfp4_scale: bool = False,
    mmap: bool = False,
    no_host: bool = False,
    xdna: bool = False,
    lazy_mode: str = "auto",
    load_mtp: bool = False,
    mtp_experts_cpu: bool = False,
    repack: bool = True,
    repack_types: frozenset[str] | None = None,
    claim_mul_mat_id: bool = False,
    spec_n_max: int = 0,
    moe_cache_mib: int = 0,
    cpu_moe_layers: frozenset[int] | None = None,
    mtp_kv_type: str = "f16",
    cache_ram_bytes: int = 0,
    ctx_checkpoints: int = 0,
    spec_host_bytes: int = 0,
    spec_checkpoint_slots: int = 0,
) -> dict[str, Any]:
    """Estimate GTT/RAM needs for every ``--n-cpu-moe`` N and pick the smallest that fits.

    Routes placement through ``moe_place.place_tensors`` (Q1) and KV/state
    sizing through ``hybrid_kv.estimate`` (Q2), computing §7.1 ``gtt_need``,
    ``anon_need``, and ``hot_cpu_file``. With MTP loading on it also adds the
    MTP draft context's own attention/indexer KV (``hybrid_kv.estimate_mtp``)
    to the pool of the MTP layer. ``moe_cache_mib`` adds the upstream
    moe-cache arena plus a fixed slack to GTT need. ``cpu_moe_layers`` selects
    an explicit expert-layer set (WP-L4a ``-ot`` placement) instead of the
    first-N rule; its row is reported under ``layer_set`` and drives ``fits``.
    ``mtp_experts_cpu`` additionally places the MTP layer's experts on the CPU;
    both placements union and each layer is counted once.
    ``cache_ram_bytes`` (llama-server ``--cache-ram``) and ``ctx_checkpoints``
    (``--ctx-checkpoints``, sized per checkpoint by
    ``hybrid_kv.estimate_checkpoint``) are host RAM held for the server's whole
    lifetime and are charged to every row's ``anon_need``.
    ``spec_host_bytes`` (the ngram-mod hash table) and ``spec_checkpoint_slots``
    (one speculative-rollback checkpoint per slot, sized like a context
    checkpoint and held even with ``--ctx-checkpoints 0``) charge n-gram
    speculation the same way.
    Returns ``{"applicable": False}`` without MoE expert tensors.
    """
    if moe_cache_mib < 0:
        raise CohercerError(f"--moe-cache-mib needs a non-negative integer, got {moe_cache_mib}")
    if ctx_checkpoints < 0:
        raise CohercerError(f"--ctx-checkpoints needs a non-negative integer, got {ctx_checkpoints}")
    if cpu_moe_layers is not None and explicit_n is not None:
        raise CohercerError(
            "--cpu-moe-layers is mutually exclusive with --n-cpu-moe/--cpu-moe; "
            "give one placement or the other."
        )
    tensors = gguf.get("tensors") or []
    all_experts = moe_expert_bytes_by_layer(tensors)
    if not all_experts:
        return {"applicable": False}

    moe_place = _load_sibling_module("moe_place")
    hybrid_kv = _load_sibling_module("hybrid_kv")

    meta = gguf["metadata"]
    arch = str(meta.get("general.architecture", "llama"))
    block_count_all = int(meta[f"{arch}.block_count"])
    layer_set: frozenset[int] | None = None
    if cpu_moe_layers is not None:
        layer_set = frozenset(int(layer) for layer in cpu_moe_layers)
        if not layer_set:
            raise CohercerError("--cpu-moe-layers needs at least one layer")
        if min(layer_set) < 0 or max(layer_set) >= block_count_all:
            raise CohercerError(
                f"--cpu-moe-layers is out of range: the model has layers "
                f"0-{block_count_all - 1}, got {format_layer_ranges(layer_set)}"
            )
    n_layer, n_layer_all = moe_place._layer_counts(tensors, meta)
    # WP-L1a: an MTP expert override is only meaningful when the MTP block is
    # loaded, so it turns MTP loading on by itself.
    if mtp_experts_cpu:
        load_mtp = True
    n_slots = n_layer_all if load_mtp else n_layer
    experts = {layer: size for layer, size in all_experts.items() if layer < n_slots}
    if not experts:
        return {"applicable": False}

    # MTP block accounting for the report: expert bytes stay on the host, the
    # remaining (attention/nextn/norm) bytes are the GTT increase.
    mtp_tensors = [
        t for t in tensors
        if (m := re.match(r"^blk\.(\d+)\.", str(t.get("name", "")))) and int(m.group(1)) >= n_layer
    ]
    mtp_expert_tensors = [
        t for t in mtp_tensors if _MOE_EXPERT_TENSOR_RE.match(str(t.get("name", "")))
    ]
    mtp_expert_bytes = sum(int(t["nbytes"]) for t in mtp_expert_tensors)
    mtp_bytes = sum(int(t["nbytes"]) for t in mtp_tensors)

    kv_est = hybrid_kv.estimate(
        meta,
        ctx=ctx,
        kv_type=kv_type,
        n_seq_max=parallel,
        ubatch=ubatch,
        spec_n_max=spec_n_max,
        kv_unified=kv_unified,
        swa_full=swa_full,
    )
    if kv_est["recurrent_layers"] == 0 and kv_est["indexer_layers"] == 0:
        legacy_kv = compute_kv_cache_bytes(
            meta, ctx, kv_type, parallel=parallel, swa_full=swa_full,
            ubatch=ubatch, kv_unified=kv_unified, ngl=ngl,
        )
        cpu_kv_bytes = int(legacy_kv["cpu_bytes"])
        kv = {
            **kv_est,
            "bytes": kv_est["total_bytes"],
            "full_bytes": legacy_kv["full_bytes"],
            "swa_bytes": legacy_kv["swa_bytes"],
            "cpu_bytes": cpu_kv_bytes,
            "gpu_bytes": max(kv_est["total_bytes"] - cpu_kv_bytes, 0),
            "slots": legacy_kv["slots"],
            "full_slots": legacy_kv["full_slots"],
            "swa_slots": legacy_kv["swa_slots"],
            "full_tokens": legacy_kv["full_tokens"],
            "swa_tokens": legacy_kv["swa_tokens"],
        }
    else:
        total_slots = kv_est["attn_layers"] + kv_est["recurrent_layers"]
        first_gpu = _i_gpu_start(n_slots, ngl)
        if first_gpu <= 0:
            cpu_kv_bytes = 0
        else:
            cpu_frac = min(first_gpu, n_slots) / max(n_slots, 1)
            cpu_kv_bytes = int(round(kv_est["total_bytes"] * cpu_frac))
        kv = {
            **kv_est,
            "bytes": kv_est["total_bytes"],
            "full_bytes": kv_est["kv_bytes"],
            "swa_bytes": 0,
            "cpu_bytes": cpu_kv_bytes,
            "gpu_bytes": max(kv_est["total_bytes"] - cpu_kv_bytes, 0),
            "slots": total_slots,
            "full_slots": kv_est["attn_layers"],
            "swa_slots": 0,
            "full_tokens": ctx,
            "swa_tokens": 0,
        }

    weights = sum(int(t["nbytes"]) for t in tensors)
    xdna_types = XDNA_WEIGHT_TYPES if xdna else frozenset()
    eff_ngl = (n_slots + 1) if ngl is None else int(ngl)
    compute_margin = compute_moe_compute_margin_bytes(ubatch=ubatch, batch=batch)
    # The cache arena is a Vulkan0 allocation: count its full size plus slack in every row.
    moe_cache_bytes = 0
    if moe_cache_mib > 0:
        moe_cache_bytes = int(moe_cache_mib) * _MIB + MOE_CACHE_SLACK_BYTES

    # llama-server's host prompt cache (--cache-ram) and its per-slot context
    # checkpoints are anonymous RAM for the whole server lifetime: charge both
    # to every row's anon_need. Checkpoints exist even without a prompt cache
    # and even when cohercer does not emit --ctx-checkpoints (the upstream
    # default is 32), and a hybrid/SWA model's checkpoint is its full
    # recurrent state, so this is not a rounding term.
    prompt_cache_bytes = max(int(cache_ram_bytes), 0)
    checkpoint_each_bytes = 0
    ctx_checkpoint_bytes = 0
    if ctx_checkpoints > 0:
        checkpoint_each_bytes = estimate_ctx_checkpoint_bytes(
            gguf, kv_type, swa_full=swa_full, spec_n_max=spec_n_max
        )
        # --ctx-checkpoints is a per-slot maximum (server-context.cpp).
        ctx_checkpoint_bytes = checkpoint_each_bytes * int(ctx_checkpoints) * max(int(parallel), 1)
    spec_ckpt_bytes = 0
    if spec_checkpoint_slots > 0:
        spec_each = checkpoint_each_bytes or estimate_ctx_checkpoint_bytes(
            gguf, kv_type, swa_full=swa_full, spec_n_max=spec_n_max
        )
        spec_ckpt_bytes = spec_each * int(spec_checkpoint_slots)
    spec_total_bytes = max(int(spec_host_bytes), 0) + spec_ckpt_bytes
    host_cache_bytes = prompt_cache_bytes + ctx_checkpoint_bytes + spec_total_bytes

    # WP-L1a: llama.cpp serves MTP from a *second* context that holds only the
    # NextN block (common/speculative.cpp:3243-3251; llama-model.cpp:3489-3498),
    # so its attention/indexer KV is additional to the trunk estimate.  It is
    # allocated on the device of the MTP layer (llama-kv-cache.cpp:214-220) and
    # never holds recurrent/PLE state (n_rs_seq = 0, filter_recr = false).
    mtp_kv = hybrid_kv.estimate_mtp(
        meta,
        ctx=ctx,
        kv_type=mtp_kv_type,
        n_seq_max=parallel,
        ubatch=ubatch,
        kv_unified=kv_unified,
        swa_full=swa_full,
    )
    mtp_first_gpu = _i_gpu_start(n_slots, ngl)
    # The MTP block is layer n_layer; it sits on the GPU when the offload window
    # reaches it (llama.cpp picks the cache buffer from model.dev_layer()).
    mtp_kv_on_gpu = n_layer >= mtp_first_gpu
    mtp_kv_gpu_bytes = int(mtp_kv["total_bytes"]) if (load_mtp and mtp_kv_on_gpu) else 0
    mtp_kv_cpu_bytes = int(mtp_kv["total_bytes"]) - mtp_kv_gpu_bytes if load_mtp else 0

    # WP-L1a: where the -ot CPU override actually parks the MTP experts.  The
    # placement is llama.cpp's: repackable CPU weights become anonymous
    # CPU_REPACK buffers (RAM), not file-backed pages.
    repack_set = repack_types
    if repack_set is None:
        repack_set = moe_place.host_repack_types()
    mtp_expert_pools = {
        "cpu_repack_anon": 0,
        "cpu_file": 0,
        "cpu_anon": 0,
        "vulkan_host": 0,
        "xdna_host_pinned": 0,
    }
    for tensor in (mtp_expert_tensors if mtp_experts_cpu else []):
        name = str(tensor.get("name", ""))
        dtype = str(tensor.get("type", ""))
        nbytes = int(tensor["nbytes"])
        repackable = bool(repack) and dtype in repack_set
        if (
            xdna_types
            and dtype in xdna_types
            and name.endswith(".weight")
            and claim_mul_mat_id
        ):
            pool = "xdna_host_pinned"
        elif mmap:
            pool = "cpu_repack_anon" if repackable else "cpu_file"
        elif no_host:
            pool = "cpu_repack_anon" if repackable else "cpu_anon"
        else:
            # No mmap and a host buffer is allowed: llama.cpp chooses
            # Vulkan_Host, a pinned host buffer (moe_place.place_tensors).
            pool = "vulkan_host"
        mtp_expert_pools[pool] += nbytes
    mtp_expert_repacked = mtp_expert_pools["cpu_repack_anon"] > 0
    mtp_expert_file_bytes = mtp_expert_pools["cpu_file"]

    def _row(n: int, layers: frozenset[int] | None = None) -> dict[str, Any]:
        placed = moe_place.place_tensors(
            tensors,
            meta,
            n_cpu_moe=n,
            cpu_moe_layers=layers,
            ngl=eff_ngl,
            mmap=mmap,
            no_host=no_host,
            lazy_mode=lazy_mode,
            load_mtp=load_mtp,
            mtp_experts_cpu=mtp_experts_cpu,
            xdna_types=xdna_types,
            claim_mul_mat_id=claim_mul_mat_id,
            repack=repack,
            repack_types=repack_types,
            vulkan_nvfp4_scale=vulkan_nvfp4_scale,
        )
        gtt = (
            placed["vulkan0"]
            + placed["vulkan_host"]
            + kv["gpu_bytes"]
            + mtp_kv_gpu_bytes
            + compute_margin
            + moe_cache_bytes
        )
        anon_need = (
            placed["cpu_anon"]
            + placed["cpu_repack_anon"]
            + placed["xdna_host_pinned"]
            + kv["cpu_bytes"]
            + mtp_kv_cpu_bytes
            + MOE_RAM_MARGIN_BYTES
            + host_cache_bytes
        )
        hot_cpu_file = placed["hot_cpu_file"]
        cpu_total = placed["cpu_anon"] + placed["cpu_repack_anon"] + placed["cpu_file"]
        gtt_short = 0 if gtt_free_bytes is None else max(gtt - gtt_free_bytes, 0)
        ram_short = shared_short = 0
        if mem_available_bytes is not None:
            ram_short = max(anon_need - mem_available_bytes, 0)
            shared_short = max(gtt + anon_need - mem_available_bytes, 0)
        if layers is None:
            override = sum(size for layer, size in experts.items() if layer < n)
        else:
            override = sum(size for layer, size in experts.items() if layer in layers)
        return {
            "n_cpu_moe": n,
            "expert_override_bytes": override,
            "vulkan0_bytes": placed["vulkan0"],
            "vulkan_host_bytes": placed["vulkan_host"],
            "xdna_host_bytes": placed["xdna_host_pinned"],
            "cpu_anon_bytes": placed["cpu_anon"],
            "cpu_repack_anon_bytes": placed["cpu_repack_anon"],
            "cpu_bytes": cpu_total,
            "hot_cpu_file_bytes": hot_cpu_file,
            "file_backed_bytes": hot_cpu_file,
            "lazy_file_bytes": placed["lazy_file"],
            "skipped_mtp_bytes": placed["skipped_mtp"],
            "gtt_need_bytes": gtt,
            "moe_cache_bytes": moe_cache_bytes,
            "mtp_kv_gpu_bytes": mtp_kv_gpu_bytes,
            "mtp_kv_cpu_bytes": mtp_kv_cpu_bytes,
            "anon_need_bytes": anon_need,
            "ram_need_bytes": anon_need,
            "gtt_short_bytes": gtt_short,
            "ram_short_bytes": ram_short,
            "shared_short_bytes": shared_short,
            "fits": gtt_short == 0 and shared_short == 0,
        }

    rows = [_row(n) for n in range(n_slots + 1)]
    selected = next((r["n_cpu_moe"] for r in rows if r["fits"]), None)
    # Used only when nothing fits and the user forces a launch: smallest worst-case shortfall.
    best_effort = min(rows, key=lambda r: (max(r["gtt_short_bytes"], r["shared_short_bytes"]), r["n_cpu_moe"]))
    layer_set_row: dict[str, Any] | None = None
    if layer_set is not None:
        layer_set_row = _row(0, layer_set)
        layer_set_row["layers"] = sorted(layer_set)
        layer_set_row["layer_set_regex"] = cpu_moe_layers_regex(layer_set)

    notes: list[str] = []
    stock_cpu = 0
    if not vulkan_nvfp4_scale:
        capable = moe_place.place_tensors(
            tensors,
            meta,
            n_cpu_moe=0,
            ngl=eff_ngl,
            mmap=mmap,
            no_host=no_host,
            lazy_mode=lazy_mode,
            load_mtp=load_mtp,
            mtp_experts_cpu=mtp_experts_cpu,
            xdna_types=xdna_types,
            claim_mul_mat_id=claim_mul_mat_id,
            repack=repack,
            repack_types=repack_types,
            vulkan_nvfp4_scale=True,
        )
        capable_cpu = capable["cpu_anon"] + capable["cpu_repack_anon"] + capable["cpu_file"]
        stock_cpu = rows[0]["cpu_bytes"] - capable_cpu
    if stock_cpu:
        notes.append(
            f"Stock Vulkan cannot run NVFP4 weights with .scale: {_fmt_gib(stock_cpu)} stays in the CPU "
            "buffer at every N, whatever --ngl says."
        )
    if layer_set is None and len(rows) > 1 and len({r["gtt_need_bytes"] for r in rows}) == 1:
        notes.append(
            "--n-cpu-moe frees no memory here: it only moves experts between Vulkan0 and Vulkan_Host "
            "(both GTT) or leaves CPU tensors where they are. Pass --no-host to llama-server to move them to RAM."
        )

    if layer_set is None and rows[-1]["xdna_host_bytes"] > rows[0]["xdna_host_bytes"]:
        notes.append(
            "ggml-xdna is loaded: a higher --n-cpu-moe moves supported experts to XDNA_Host (RAM). "
            "That lowers GTT need, not the GTT+RAM total."
        )

    if compute_margin != MOE_COMPUTE_MARGIN_BYTES:
        notes.append(
            f"-ub {int(ubatch)} / -b {int(batch)} sized by the measured WP-L3 slope: "
            f"compute/scratch margin {_fmt_gib(compute_margin)} (base {_fmt_gib(MOE_COMPUTE_MARGIN_BYTES)} "
            f"at -ub {MOE_COMPUTE_UBATCH_BASE})."
        )

    if moe_cache_bytes:
        notes.append(
            f"--moe-cache-mib {int(moe_cache_mib)}: the Vulkan0 expert cache adds "
            f"{_fmt_mib(moe_cache_bytes)} to GTT need ({moe_cache_mib} MiB + "
            f"{_fmt_mib(MOE_CACHE_SLACK_BYTES)} slack) in every row."
        )

    if host_cache_bytes:
        parts: list[str] = []
        if prompt_cache_bytes:
            parts.append(
                f"--cache-ram {prompt_cache_bytes // _MIB} MiB ({_fmt_gib(prompt_cache_bytes)})"
            )
        if ctx_checkpoint_bytes:
            parts.append(
                f"{int(ctx_checkpoints)} context checkpoints/slot x {max(int(parallel), 1)} slot(s) "
                f"x {_fmt_mib(checkpoint_each_bytes)} ({_fmt_gib(ctx_checkpoint_bytes)})"
            )
        notes.append(
            "host prompt cache/context checkpoints: " + " + ".join(parts)
            + f" = {_fmt_gib(host_cache_bytes)} of anonymous RAM held for the whole server run, "
            "charged to RAM need in every row (llama.cpp keeps it outside the KV cache); "
            "--cache-ram 0 and --extra-arg=--ctx-checkpoints=0 remove them."
        )

    if layer_set is not None and layer_set_row is not None:
        notes.append(
            f"--cpu-moe-layers {format_layer_ranges(layer_set)}: -ot "
            f"'{layer_set_row['layer_set_regex']}=CPU' keeps {len(layer_set)} expert layers in "
            f"the CPU buffer ({_fmt_gib(layer_set_row['expert_override_bytes'])} of experts); "
            "no --n-cpu-moe is emitted."
        )
        missing = sorted(layer for layer in layer_set if layer not in experts)
        if missing:
            notes.append(
                f"--cpu-moe-layers: layer(s) {format_layer_ranges(missing)} have no expert "
                "tensors in the modeled trunk (skipped)."
            )

    if load_mtp and mtp_kv["total_bytes"]:
        mtp_kv_pool = "Vulkan0 GTT" if mtp_kv_gpu_bytes else "host RAM"
        notes.append(
            f"MTP draft context: llama.cpp runs a second context that caches only "
            f"blk.{n_layer} ({mtp_kv['attn_layers']} attention + {mtp_kv['indexer_layers']} "
            f"indexer layer), adding {_fmt_mib(mtp_kv['total_bytes'])} of {mtp_kv_type} KV "
            f"to {mtp_kv_pool}; it holds no recurrent state."
        )

    if mtp_experts_cpu:
        places = ", ".join(
            f"{_fmt_mib(size)} {pool}" for pool, size in mtp_expert_pools.items() if size
        ) or "no bytes"
        if mtp_expert_repacked and mtp_expert_file_bytes == 0:
            detail = "all in anonymous CPU repack buffers counted in RAM need, not file-backed"
        elif mtp_expert_bytes and mtp_expert_file_bytes == mtp_expert_bytes:
            detail = "file-backed host bytes"
        else:
            detail = "split across host pools (see mtp_expert_pools)"
        notes.append(
            f"MTP (--spec-type {MTP_SPEC_TYPE}): blk.{n_layer} expert weights "
            f"({_fmt_mib(mtp_expert_bytes)}) stay host-resident via "
            f"-ot '{mtp_expert_override(n_layer)}' -> {places}; {detail}. Only the remaining "
            f"{_fmt_mib(mtp_bytes - mtp_expert_bytes)} non-expert bytes raise GTT need."
        )

    warnings: list[str] = []
    if gtt_free_bytes is None:
        warnings.append("amdgpu GTT usage unreadable; the Vulkan0 limit was not checked.")
    if mem_available_bytes is None:
        warnings.append("MemAvailable unreadable; the RAM limit was not checked.")

    explicit: dict[str, Any] | None = None
    if explicit_n is not None:
        eff = n_slots if explicit_n == CPU_MOE_ALL else min(explicit_n, n_slots)
        explicit = dict(rows[eff])
        if not explicit["fits"]:
            warnings.append(
                f"User CPU-MoE setting (effective N={eff}) does not fit: "
                f"GTT short {_fmt_gib(explicit['gtt_short_bytes'])}, "
                f"shared RAM short {_fmt_gib(explicit['shared_short_bytes'])}. Keeping the user value."
            )

    if layer_set_row is not None and not layer_set_row["fits"]:
        warnings.append(
            f"User --cpu-moe-layers {format_layer_ranges(layer_set or ())} does not fit: "
            f"GTT short {_fmt_gib(layer_set_row['gtt_short_bytes'])}, "
            f"shared RAM short {_fmt_gib(layer_set_row['shared_short_bytes'])}. Keeping the layer set."
        )

    if layer_set_row is not None:
        chosen = layer_set_row
    elif explicit is not None:
        chosen = explicit
    else:
        chosen = rows[selected] if selected is not None else None
    shown = chosen if chosen is not None else best_effort
    if shown["file_backed_bytes"] and mem_available_bytes is not None:
        cache_room = max(mem_available_bytes - shown["gtt_need_bytes"] - shown["ram_need_bytes"], 0)
        if shown["file_backed_bytes"] > cache_room:
            warnings.append(
                f"mmap: {_fmt_gib(shown['file_backed_bytes'])} of weights are page cache but only "
                f"{_fmt_gib(cache_room)} is left for them; expect slow disk re-reads."
            )

    return {
        "schema": "cohercer/moe-preflight/v2",
        "applicable": True,
        "model_path": str(gguf.get("path", "<model.gguf>")),
        "model_name": str(meta.get("general.name", "")),
        "architecture": arch,
        "ctx": ctx,
        "kv_type": kv_type,
        "ubatch": int(ubatch),
        "batch": int(batch),
        "block_count": block_count_all,
        "n_layer": n_layer,
        "trunk_blocks": n_slots,
        "expert_layers": len(experts),
        "weights_bytes": weights,
        "expert_bytes": sum(experts.values()),
        "kv": kv,
        "ngl": ngl,
        "parallel": parallel,
        "vulkan_nvfp4_scale": vulkan_nvfp4_scale,
        "mmap": mmap,
        "no_host": no_host,
        "xdna": xdna,
        "lazy_mode": lazy_mode,
        "load_mtp": load_mtp,
        "mtp_experts_cpu": mtp_experts_cpu,
        "mtp_layer": n_layer if n_layer < n_layer_all else None,
        "mtp_bytes": mtp_bytes,
        "mtp_expert_bytes": mtp_expert_bytes,
        "mtp_nonexpert_bytes": mtp_bytes - mtp_expert_bytes,
        "mtp_expert_pools": mtp_expert_pools,
        "mtp_expert_repacked": mtp_expert_repacked,
        "mtp_expert_file_bytes": mtp_expert_file_bytes,
        "mtp_kv_type": mtp_kv_type,
        "mtp_kv": mtp_kv,
        "mtp_kv_gpu_bytes": mtp_kv_gpu_bytes,
        "mtp_kv_cpu_bytes": mtp_kv_cpu_bytes,
        "repack": repack,
        "spec_n_max": spec_n_max,
        "claim_mul_mat_id": claim_mul_mat_id,
        "notes": notes,
        "compute_margin_bytes": compute_margin,
        "ram_margin_bytes": MOE_RAM_MARGIN_BYTES,
        "moe_cache_bytes": moe_cache_bytes,
        "moe_cache_mib": int(moe_cache_mib),
        "cache_ram_bytes": prompt_cache_bytes,
        "cache_ram_mib": prompt_cache_bytes // _MIB,
        "ctx_checkpoints": int(ctx_checkpoints),
        "ctx_checkpoint_bytes": ctx_checkpoint_bytes,
        "ctx_checkpoint_each_bytes": checkpoint_each_bytes,
        "spec_host_bytes": int(spec_host_bytes),
        "spec_checkpoint_bytes": spec_ckpt_bytes,
        "spec_total_bytes": spec_total_bytes,
        "gtt_free_bytes": gtt_free_bytes,
        "mem_available_bytes": mem_available_bytes,
        "rows": rows,
        "selected_n": selected,
        "best_effort_n": best_effort["n_cpu_moe"],
        "explicit_n": explicit_n,
        "explicit": explicit,
        "cpu_moe_layers": sorted(layer_set) if layer_set is not None else None,
        "layer_set": layer_set_row,
        "fits": chosen is not None and chosen["fits"],
        "warnings": warnings,
    }


def format_moe_preflight(report: dict[str, Any]) -> str:
    """Render a compact estimate table for a ``compute_moe_preflight`` report."""
    kv = report["kv"]
    swa = f", {kv['swa_slots']} sliding-window @ {kv['swa_tokens']} tok" if kv["swa_slots"] else ""
    lines = [
        f"MoE preflight: {report['model_name'] or Path(report['model_path']).name} "
        f"({report['architecture']}) ctx={report['ctx']} kv={report['kv_type']}",
        f"  weights {_fmt_gib(report['weights_bytes'])} (experts {_fmt_gib(report['expert_bytes'])} "
        f"in {report['expert_layers']} layers) | KV {_fmt_mib(kv['bytes'])} "
        f"({kv['slots']} cache slots: {kv['full_slots']} full{swa})",
        f"  build: Vulkan NVFP4+scale {'yes' if report['vulkan_nvfp4_scale'] else 'no (stock)'} | "
        f"ngl={'all' if report['ngl'] is None else report['ngl']} parallel={report['parallel']} "
        f"load={'mmap' if report['mmap'] else 'anonymous'}{' no-host' if report['no_host'] else ''} "
        f"ggml-xdna={'yes' if report['xdna'] else 'no'}",
        f"  margins: GTT +{_fmt_gib(report['compute_margin_bytes'])}, RAM +{_fmt_gib(report['ram_margin_bytes'])}"
        f" | free: GTT {_fmt_gib(report['gtt_free_bytes'])}, MemAvailable {_fmt_gib(report['mem_available_bytes'])}",
    ]
    cache_ram_bytes = int(report.get("cache_ram_bytes") or 0)
    ctx_checkpoint_bytes = int(report.get("ctx_checkpoint_bytes") or 0)
    if cache_ram_bytes or ctx_checkpoint_bytes:
        lines.append(
            f"  host cache: --cache-ram {int(report.get('cache_ram_mib') or 0)} MiB "
            f"({_fmt_gib(cache_ram_bytes)}) + {int(report.get('ctx_checkpoints') or 0)} context "
            f"checkpoints x {_fmt_mib(report.get('ctx_checkpoint_each_bytes') or 0)} "
            f"({_fmt_gib(ctx_checkpoint_bytes)}) in RAM need"
        )
    if int(report.get("spec_total_bytes") or 0):
        lines.append(
            f"  n-gram speculation: ngram-mod table {_fmt_mib(report.get('spec_host_bytes') or 0)} + "
            f"rollback checkpoint {_fmt_mib(report.get('spec_checkpoint_bytes') or 0)} "
            f"({_fmt_gib(report['spec_total_bytes'])}) in RAM need"
        )
    lines.extend([
        "  Vulkan0/Vk_Host/XDNA_Host/CPU = model buffers; GTT need and RAM need add KV and margins "
        "and share physical memory.",
        f"  {'N':>3}  {'Vulkan0':>10}  {'Vk_Host':>10}  {'XDNA_Host':>10}  {'CPU':>10}  "
        f"{'GTT need':>10}  {'RAM need':>10}  fit",
    ])

    def _verdict(row: dict[str, Any]) -> str:
        if row["fits"]:
            return "yes"
        keys = (("GTT", "gtt_short_bytes"), ("RAM", "ram_short_bytes"), ("GTT+RAM", "shared_short_bytes"))
        return "no (" + ", ".join(name for name, key in keys if row[key]) + " short)"

    def _cells(row: dict[str, Any]) -> str:
        values = (row[key] for key in (
            "vulkan0_bytes", "vulkan_host_bytes", "xdna_host_bytes", "cpu_bytes",
            "gtt_need_bytes", "ram_need_bytes"))
        return "  ".join(f"{_fmt_gib(v):>10}" for v in values)

    for row in report["rows"]:
        lines.append(f"  {row['n_cpu_moe']:>3}  {_cells(row)}  {_verdict(row)}")
    layer_row = report.get("layer_set")
    if layer_row is not None:
        lines.append(f"  {'set':>3}  {_cells(layer_row)}  {_verdict(layer_row)}")
    if layer_row is not None:
        layers = format_layer_ranges(layer_row.get("layers") or ())
        lines.append(
            f"  User override: --cpu-moe-layers {layers} "
            f"({len(layer_row.get('layers') or ())} layers, "
            f"{'fits' if layer_row['fits'] else 'DOES NOT FIT'})"
        )
    elif report["explicit_n"] is not None:
        shown = "all layers" if report["explicit_n"] == CPU_MOE_ALL else f"N={report['explicit_n']}"
        lines.append(f"  User override: {shown} ({'fits' if report['fits'] else 'DOES NOT FIT'})")
    elif report["selected_n"] is not None:
        lines.append(f"  Selected: --n-cpu-moe {report['selected_n']} (smallest N that fits)")
    else:
        best = report["rows"][report["best_effort_n"]]
        lines.append(
            f"  NO N FITS the estimate. Closest is N={best['n_cpu_moe']}: GTT short "
            f"{_fmt_gib(best['gtt_short_bytes'])}, shared RAM short {_fmt_gib(best['shared_short_bytes'])}. "
            "Free memory or lower --ctx (serve warns and launches unless --strict-preflight)."
        )
    lines.extend(f"  NOTE: {msg}" for msg in report["notes"])
    lines.extend(f"  WARNING: {msg}" for msg in report["warnings"])
    return "\n".join(lines)


def parse_user_cpu_moe(extra_args: list[str] | None, env: dict[str, str] | None = None) -> int | None:
    """Return the CPU-MoE setting the user passes to llama-server, if any.

    ``CPU_MOE_ALL`` for ``--cpu-moe``; otherwise the largest ``--n-cpu-moe`` value
    (llama.cpp accumulates the overrides). ``env`` supplies the LLAMA_ARG_* forms.
    """
    values: list[int] = []

    def _count(raw: str) -> int:
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if value < 0:
            raise CohercerError(f"--n-cpu-moe needs a non-negative integer, got {raw!r}")
        return value

    tokens = list(extra_args or [])
    for idx, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        if flag.startswith("--"):
            flag = flag.replace("_", "-")
        if flag in ("-cmoe", "--cpu-moe"):
            values.append(CPU_MOE_ALL)
        elif flag in ("-ncmoe", "--n-cpu-moe"):
            values.append(_count(inline if eq else (tokens[idx + 1] if idx + 1 < len(tokens) else "")))
    if env:
        if env.get("LLAMA_ARG_CPU_MOE", "").strip().lower() in ("1", "true", "on", "enabled"):
            values.append(CPU_MOE_ALL)
        if env.get("LLAMA_ARG_N_CPU_MOE", "").strip():
            values.append(_count(env["LLAMA_ARG_N_CPU_MOE"].strip()))
    if CPU_MOE_ALL in values:
        return CPU_MOE_ALL
    return max(values) if values else None


def user_tensor_overrides(
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Return tensor overrides (``-ot`` / ``LLAMA_ARG_OVERRIDE_TENSOR``) the user adds.

    ``llama.cpp`` checks overrides in order (``src/llama-model-loader.cpp``:
    environment first, then argv) and the first ``std::regex_search`` match wins,
    so a user override can move tensors between Vulkan0, Vulkan_Host, CPU and
    XDNA_Host. The preflight only models the placement cohercer emits, so the
    layer-set path refuses these instead of reporting a stale GTT estimate.
    """
    found: list[str] = []
    env_map = os.environ if env is None else env
    for env_name in _OVERRIDE_TENSOR_ENV:
        raw = str(env_map.get(env_name, "") or "").strip()
        if raw:
            found.append(f"env {env_name}={raw!r}")
    tokens = list(extra_args or ())
    for idx, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm not in _OVERRIDE_TENSOR_FLAGS:
            continue
        if eq:
            found.append(f"argv {token!r}")
        else:
            value = tokens[idx + 1] if idx + 1 < len(tokens) else ""
            found.append(f"argv {flag} {value!r}".strip())
    return found


def refuse_extra_tensor_overrides(
    extra_args: list[str] | None,
    env: Mapping[str, str] | None = None,
) -> None:
    """Raise when a ``--cpu-moe-layers`` launch also carries other ``-ot`` overrides."""
    overrides = user_tensor_overrides(extra_args, env)
    if not overrides:
        return
    raise CohercerError(
        "--cpu-moe-layers cannot be combined with other llama-server tensor overrides "
        f"({', '.join(overrides)}): llama.cpp applies the first matching -ot, so the "
        "preflight could not model the real placement. Fold those tensors into "
        "--cpu-moe-layers, or drop the extra -ot/LLAMA_ARG_OVERRIDE_TENSOR."
    )


def effective_n_cpu_moe(
    extra_args: list[str] | None = None,
    env: Mapping[str, str] | None = None,
    cli_value: int | None = None,
    preset_value: int | None = None,
) -> int | None:
    """Resolve effective ``--n-cpu-moe`` / ``--cpu-moe`` using ``effective_server_setting``.

    Returns ``CPU_MOE_ALL`` when ``--cpu-moe`` / ``-cmoe`` (or truthy
    ``LLAMA_ARG_CPU_MOE``) is active, otherwise the effective ``--n-cpu-moe``
    integer, or ``None`` when unset.
    """
    cpu_moe = effective_server_setting(
        ("-cmoe", "--cpu-moe"),
        ("LLAMA_ARG_CPU_MOE",),
        extra_args=extra_args,
        env=env,
        has_value=False,
    )
    n_cpu_moe = effective_server_setting(
        ("-ncmoe", "--n-cpu-moe"),
        ("LLAMA_ARG_N_CPU_MOE",),
        extra_args=extra_args,
        env=env,
        cli_value=cli_value,
        preset_value=preset_value,
    )
    parsed_n: int | None = None
    if n_cpu_moe["value"] is not None:
        raw = n_cpu_moe["value"]
        try:
            parsed_n = int(raw)
        except (TypeError, ValueError) as exc:
            raise CohercerError(f"--n-cpu-moe needs a non-negative integer, got {raw!r}") from exc
        if parsed_n < 0:
            raise CohercerError(f"--n-cpu-moe needs a non-negative integer, got {raw!r}")
    if cpu_moe["value"]:
        return CPU_MOE_ALL
    return parsed_n


def run_moe_preflight(
    model_path: str | Path,
    ctx: int,
    kv_type: str,
    explicit_n: int | None = None,
    parallel: int = 1,
    swa_full: bool = False,
    **placement: Any,
) -> dict[str, Any]:
    """Read the GGUF header plus live GTT/MemAvailable and run ``compute_moe_preflight``.

    ``placement`` passes the keyword-only build and offload settings through.
    """
    gguf = read_gguf_model_tensors(model_path)
    gpu = read_gpu_memory_info()
    total, used = gpu.get("gtt_total_bytes"), gpu.get("gtt_used_bytes")
    # Fit against the memguard stop line (10.88 GiB), not the raw GTT size: Q7 wave 3 saw
    # N=8 picked at 10.91 GiB need then stopped at 10.90 GiB peak.
    if total is not None:
        total = min(total, GTT_STOP_BYTES)
    gtt_free = max(total - used, 0) if total is not None and used is not None else None
    return compute_moe_preflight(
        gguf,
        ctx=ctx,
        kv_type=kv_type,
        gtt_free_bytes=gtt_free,
        mem_available_bytes=read_mem_available_bytes(),
        explicit_n=explicit_n,
        parallel=parallel,
        swa_full=swa_full,
        **placement,
    )


MOE_PAIR_SEARCH_N: tuple[int, ...] = (10, 14, 18)
MOE_PAIR_SEARCH_CACHE_MIB: tuple[int, ...] = (0, 400, 960, 1920)


def compute_moe_pair_search(
    gguf: dict[str, Any],
    ctx: int,
    kv_type: str,
    gtt_target_bytes: int,
    **placement: Any,
) -> list[dict[str, Any]]:
    """K-C1 grid: which (N, cache_mib) pairs keep predicted GTT need within the target.

    Returns one dict per feasible pair with ``n_cpu_moe``, ``moe_cache_mib`` and
    ``gtt_need_bytes``. Each cache size is evaluated by ``compute_moe_preflight``
    at the same target, so the cache is counted in every row (WP-O1).
    """
    feasible: list[dict[str, Any]] = []
    for cache_mib in MOE_PAIR_SEARCH_CACHE_MIB:
        report = compute_moe_preflight(
            gguf,
            ctx=ctx,
            kv_type=kv_type,
            gtt_free_bytes=int(gtt_target_bytes),
            mem_available_bytes=None,
            moe_cache_mib=cache_mib,
            **placement,
        )
        if not report.get("applicable"):
            return []
        for n in MOE_PAIR_SEARCH_N:
            if n >= len(report["rows"]):
                continue
            row = report["rows"][n]
            if row["gtt_need_bytes"] <= gtt_target_bytes:
                feasible.append({
                    "n_cpu_moe": n,
                    "moe_cache_mib": cache_mib,
                    "gtt_need_bytes": row["gtt_need_bytes"],
                    "moe_cache_bytes": row["moe_cache_bytes"],
                })
    return feasible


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
    profile: str | None = "auto",
    reasoning: str | None = None,
    reasoning_format: str | None = "deepseek",
    ubatch: int = 512,
    batch: int = 2048,
    parallel: int = 1,
    webui: bool = True,
    log_level: str | int | None = None,
    extra_args: list[str] | None = None,
    n_cpu_moe: int | None = None,
    cpu_moe_layers: str | None = None,
    threads: int | None = None,
    threads_batch: int | None = None,
    cpu_affinity: dict[str, Any] | None = None,
    flash_attn: str = "on",
    xdna: bool = True,
    moe: bool = False,
    load_mode: str | None = None,
    lazy_mode: str | None = None,
    no_repack: bool = False,
    no_host: bool = False,
    fit: str | None = None,
    allow_mlock: bool = False,
    op_offload: bool | None = None,
    moe_cache_mib: int = 0,
    moe_cache_cpu_share: float | None = None,
    cache_ram_mib: int | None = None,
    slot_save_path: str | Path | None = None,
    ctx_checkpoints: int | None = None,
    mtp_experts_cpu: bool = False,
    mtp_layer: int | None = None,
    spec_draft_n_max: int = MTP_SPEC_DRAFT_N_MAX_DEFAULT,
    spec_args: tuple[str, ...] | list[str] = (),
    env: Mapping[str, str] | None = None,
    xdna_env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build exact llama-server argv and GGML_XDNA_* environment for hybrid Vulkan0+XDNA0 serving.

    ``xdna_env`` carries preset-pinned GGML_XDNA_* defaults (e.g. the 27b per-dtype
    max-M gate). A key the caller already set in ``env`` is left to the user.
    """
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
        "-fa", flash_attn,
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
    if threads is not None:
        argv.extend(["-t", str(int(threads))])
    if threads_batch is not None:
        argv.extend(["-tb", str(int(threads_batch))])
    for flag, key in (
        ("-C", "mask"),
        ("-Cr", "range"),
        ("--cpu-strict", "strict"),
        ("-Cb", "batch_mask"),
        ("-Crb", "batch_range"),
        ("--cpu-strict-batch", "batch_strict"),
    ):
        value = (cpu_affinity or {}).get(key)
        if value is not None:
            argv.extend([flag, str(value)])
    if alias:
        argv.extend(["--alias", alias])
    # A user-supplied CPU-MoE flag in extra_args always wins over the computed value.
    if cpu_moe_layers is not None:
        if n_cpu_moe is not None or parse_user_cpu_moe(extra_args) is not None:
            raise CohercerError(
                "--cpu-moe-layers is mutually exclusive with --n-cpu-moe/-ncmoe/--cpu-moe; "
                "give one placement or the other."
            )
        # The emitted regex is only correct when nothing else overrides placement.
        refuse_extra_tensor_overrides(extra_args, os.environ)
        layers = parse_cpu_moe_layers(cpu_moe_layers)
        argv.extend(["-ot", f"{cpu_moe_layers_regex(layers)}=CPU"])
    elif n_cpu_moe is not None and parse_user_cpu_moe(extra_args) is None:
        argv.extend(["--n-cpu-moe", str(int(n_cpu_moe))])
    if moe_cache_mib > 0:
        # A passthrough copy of either flag wins over the cohercer value.
        if not _extra_has_flag(extra_args, "--moe-cache-mib"):
            argv.extend(["--moe-cache-mib", str(int(moe_cache_mib))])
        if moe_cache_cpu_share is not None and not _extra_has_flag(
            extra_args, "--moe-cache-cpu-share"
        ):
            argv.extend(["--moe-cache-cpu-share", _fmt_share(moe_cache_cpu_share)])
    # llama-server's host prompt cache defaults to 8192 MiB upstream. Emit an
    # explicit budget unless the tree lacks the flag or the user already set it
    # (passthrough -cram/--cache-ram or LLAMA_ARG_CACHE_RAM, which argv would
    # otherwise silently override).
    if (
        cache_ram_mib is not None
        and not _extra_has_any_flag(extra_args, CACHE_RAM_FLAGS)
        and not str((env if env is not None else os.environ).get(CACHE_RAM_ENV, "") or "").strip()
    ):
        argv.extend(["--cache-ram", str(int(cache_ram_mib))])
    if mtp_experts_cpu:
        # WP-L1a: ``--spec-type draft-mtp`` is what makes llama-server load the
        # MTP block (common/common.cpp:1727 sets mparams.load_mtp for the
        # DRAFT_MTP type). ``--nextn`` exists but is IMATRIX-only
        # (common/arg.cpp:3201-3207) and ``--mtp`` is download-only
        # (common/arg.cpp:3101-3107), so neither belongs in the server argv.
        if mtp_layer is None:
            raise CohercerError(
                "MTP expert CPU offload needs the model's MTP layer index from the "
                "MoE preflight n_layer; see --mtp."
            )
        # --spec-type accumulates upstream, so a passthrough list (CLI or
        # LLAMA_ARG_SPEC_TYPE) that omits draft-mtp would silently disable MTP.
        # Add it only when the effective list lacks it.
        if MTP_SPEC_TYPE not in effective_spec_types(extra_args, env):
            argv.extend(["--spec-type", MTP_SPEC_TYPE])
        if not _extra_has_flag(extra_args, "--spec-draft-n-max"):
            argv.extend(["--spec-draft-n-max", str(int(spec_draft_n_max))])
        argv.extend(["-ot", mtp_expert_override(mtp_layer)])
    # Pre-resolved n-gram speculation tokens (resolve_ngram_spec): already free
    # of anything the user passes through, so they never duplicate a flag.
    argv.extend(str(a) for a in spec_args)
    if load_mode is not None:
        argv.extend(["-lm", str(load_mode)])
    if lazy_mode is not None:
        argv.extend(["-lzm", str(lazy_mode)])
    if no_repack:
        argv.append("-nr")
    # Keep CPU-list weights in anonymous RAM: a passthrough copy (CLI or
    # LLAMA_ARG_NO_HOST) already reaches llama-server, so never duplicate it.
    env_source = env if env is not None else os.environ
    if (
        no_host
        and not _extra_has_flag(extra_args, "--no-host")
        and not _llama_env_truthy(env_source.get("LLAMA_ARG_NO_HOST"))
    ):
        argv.append("--no-host")
    if op_offload is False:
        argv.append("--no-op-offload")
    eff_fit = fit if fit is not None else ("off" if moe else None)
    if eff_fit is not None:
        argv.extend(["-fit", str(eff_fit)])
    if reasoning:
        argv.extend(["--reasoning", reasoning])
    if reasoning_format:
        argv.extend(["--reasoning-format", reasoning_format])
    # WP-O5: KV slot persistence is opt-in (--slot-dir); both flags stay absent
    # when it is off so stock launches are byte-identical.
    if slot_save_path is not None:
        argv.extend(["--slot-save-path", str(slot_save_path)])
    if ctx_checkpoints is not None:
        argv.extend(["--ctx-checkpoints", str(int(ctx_checkpoints))])
    if extra_args:
        for item in extra_args:
            if item == "--mlock" and not allow_mlock:
                raise CohercerError("--mlock is forbidden for unified-memory APU hybrid serving")
            argv.append(item)

    server_env: dict[str, str] = {}
    if xdna:
        eff_log_level = (
            str(log_level) if log_level is not None else os.environ.get("GGML_XDNA_LOG_LEVEL", "2")
        )
        server_env = {
            "GGML_BACKEND_PATH": str(backend_so),
            "GGML_XDNA_MODE": "accel",
            "GGML_XDNA_PROFILE": profile or "auto",
            "GGML_XDNA_FAST_MATH": "1",
            "GGML_XDNA_STATS": "1",
            "GGML_XDNA_STATS_OUT": str(stats_out),
            "GGML_XDNA_LOG_LEVEL": eff_log_level,
        }
        if moe:
            server_env["GGML_XDNA_CLAIM_MUL_MAT_ID"] = "0"
        user_env = env if env is not None else os.environ
        for key, value in (xdna_env or {}).items():
            if key not in XDNA_ENV_KEYS:
                raise CohercerError(f"preset xdna_env key {key!r} is not a known GGML_XDNA_* key")
            if not str(user_env.get(key, "")).strip():
                server_env[key] = str(value)
    return {
        "argv": argv,
        "env": server_env,
        "stats_out": str(stats_out),
        "xdna": bool(xdna),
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
            "inkling-2-mini": {
                "name": "Inkling 2 Mini UD", "reasoning": True, "tool_call": True,
                "interleaved": {"field": "reasoning_content"},
                "limit": {"context": 32768, "output": int(output_limit)},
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
        if "inkling" in model.lower():
            # Numeric effort only reaches the template via kwargs; llama-server
            # drops a non-string top-level "reasoning_effort".
            payload["chat_template_kwargs"]["reasoning_effort"] = 0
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


def collect_doctor_report(load_xdna: bool = True) -> dict[str, Any]:
    """Gather full local environment, hardware, driver, binary, profile, and model checks.

    ``load_xdna`` mirrors ``serve``'s backend choice: when False the report says
    the plugin is disabled instead of requiring it to exist.
    """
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
    env_disabled = os.environ.get("GGML_XDNA_DISABLE", "").strip() == "1"
    xdna_enabled = load_xdna and not env_disabled
    backend_info = {
        "path": str(backend_so),
        "found": backend_so.is_file(),
        "size_bytes": backend_so.stat().st_size if backend_so.is_file() else None,
        "xdna_enabled": xdna_enabled,
        "disabled_reason": None if xdna_enabled else ("--no-xdna" if not load_xdna else "GGML_XDNA_DISABLE=1"),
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
        and (backend_info["found"] or not xdna_enabled)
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
    report = collect_doctor_report(load_xdna=not args.no_xdna)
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
    if bk.get("xdna_enabled"):
        print(f"  {mark(bk['found']):<6} libggml-xdna.so : {bk['path']}{size_note}")
    elif bk.get("disabled_reason") == "GGML_XDNA_DISABLE=1":
        print(
            "  [INFO] libggml-xdna.so : disabled (GGML_XDNA_DISABLE=1); "
            "plugin self-disables at load (serve still sets GGML_BACKEND_PATH/GGML_XDNA_* unless --no-xdna)"
        )
    else:
        print(
            f"  [INFO] libggml-xdna.so : disabled ({bk.get('disabled_reason')}); "
            "serve will not set GGML_BACKEND_PATH/GGML_XDNA_*"
        )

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
    if int(gguf_meta["metadata"].get(f"{m['architecture']}.expert_count", 0) or 0) > 0:
        print("Note         : MoE model; this dense estimate ignores --n-cpu-moe, use './cohercer preflight'.")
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
def _launched_child_pid(pid: int, proc_root: Path = Path("/proc")) -> int | None:
    """Return the first direct child of ``pid`` from /proc, or ``None``."""
    try:
        text = (proc_root / str(pid) / "task" / str(pid) / "children").read_text(
            encoding="utf-8"
        )
    except OSError:
        return None
    for token in text.split():
        if token.isdigit():
            return int(token)
    return None


def resolve_inhibited_pid(
    pid: int,
    *,
    proc_root: Path = Path("/proc"),
    timeout: float = 5.0,
    poll: Callable[[], int | None] | None = None,
) -> int:
    """Return the llama-server PID behind a ``systemd-inhibit`` parent.

    systemd-inhibit forks the wrapped command and waits, so the Popen PID is the
    inhibitor, not llama-server. The direct child survives ``exec`` through
    systemd-run/the oom wrapper and is what ``stop``/``status`` must track. Falls
    back to ``pid`` when the child never appears (for example the inhibitor
    failed before forking); the caller's premature-exit handling then applies.
    """
    deadline = time.monotonic() + max(timeout, 0.0)
    while True:
        child = _launched_child_pid(pid, proc_root)
        if child is not None:
            return child
        if poll is not None and poll() is not None:
            return pid
        if time.monotonic() >= deadline:
            return pid
        time.sleep(0.02)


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


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 30.0) -> tuple[int | None, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as err:
        code = err.code
        try:
            body = err.read().decode("utf-8", errors="replace")
        except (OSError, ValueError):
            body = None
        err.close()
        return code, body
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


def _user_cpu_moe_from_args(flag_value: int | None, extra_args: list[str]) -> int | None:
    """Combine ``--n-cpu-moe``, passthrough llama-server flags, and LLAMA_ARG_* env."""
    if flag_value is None:
        return parse_user_cpu_moe(extra_args, env=dict(os.environ))
    if flag_value < 0:
        raise CohercerError(f"--n-cpu-moe needs a non-negative integer, got {flag_value}")
    if parse_user_cpu_moe(extra_args) is not None:
        raise CohercerError("Give --n-cpu-moe once: either the cohercer flag or the llama-server passthrough.")
    return parse_user_cpu_moe(["--n-cpu-moe", str(flag_value)], env=dict(os.environ))


def _cpu_moe_layers_from_args(args: Any, preset: dict[str, Any] | None) -> str | None:
    """Return the effective ``--cpu-moe-layers`` spec (CLI wins over the preset)."""
    spec = getattr(args, "cpu_moe_layers", None)
    if spec is None and preset:
        spec = preset.get("cpu_moe_layers")
    return spec


def _last_flag_value(argv: list[str], flags: tuple[str, ...], default: str) -> str:
    value = default
    norm_flags = {f.replace("_", "-") if f.startswith("--") else f for f in flags}
    for idx, token in enumerate(argv):
        flag, eq, inline = token.partition("=")
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm in norm_flags:
            if eq:
                value = inline
            elif idx + 1 < len(argv):
                value = argv[idx + 1]
    return value


_FORBIDDEN_LOAD_MODES = frozenset({"none", "mlock", "mmap+mlock", "dio"})
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_FALSY_ENV = frozenset({"0", "false", "no", "off"})


def check_moe_load_guard(
    extra_args: list[str] | None,
    env: dict[str, str] | None = None,
    *,
    force: bool = False,
) -> list[str]:
    """Enforce §7 Rule 6 load/lazy/XDNA safety guard on MoE and Qwen4 launches.

    Refuses without ``--force`` if any forbidden flag or env var disables mmap,
    forces mlock/dio, turns off lazy loading, or enables ``MUL_MAT_ID`` claiming.
    Returns warning strings when ``force=True``.
    """
    violations: list[str] = []
    tokens = list(extra_args or [])
    for idx, token in enumerate(tokens):
        flag, eq, inline = token.partition("=")
        norm = flag.replace("_", "-") if flag.startswith("--") else flag
        if norm in ("--no-mmap", "--mlock", "-dio", "--direct-io"):
            violations.append(f"argv {token!r}")
        elif norm in ("-lm", "--load-mode"):
            val = inline if eq else (tokens[idx + 1] if idx + 1 < len(tokens) else "")
            if val.strip().lower() in _FORBIDDEN_LOAD_MODES:
                violations.append(f"argv {norm}={val!r}")
        elif norm in ("-lzm", "--lazy-mode"):
            val = inline if eq else (tokens[idx + 1] if idx + 1 < len(tokens) else "")
            if val.strip().lower() == "off":
                violations.append(f"argv {norm}={val!r}")

    env_map = os.environ if env is None else env
    lm_env = env_map.get("LLAMA_ARG_LOAD_MODE", "").strip().lower()
    if lm_env in _FORBIDDEN_LOAD_MODES:
        violations.append(f"env LLAMA_ARG_LOAD_MODE={env_map['LLAMA_ARG_LOAD_MODE']!r}")
    lzm_env = env_map.get("LLAMA_ARG_LAZY_MODE", "").strip().lower()
    if lzm_env == "off":
        violations.append(f"env LLAMA_ARG_LAZY_MODE={env_map['LLAMA_ARG_LAZY_MODE']!r}")
    for truthy_key in ("LLAMA_ARG_MLOCK", "LLAMA_ARG_DIO", "GGML_XDNA_CLAIM_MUL_MAT_ID"):
        raw = env_map.get(truthy_key, "").strip().lower()
        if raw in _TRUTHY_ENV:
            violations.append(f"env {truthy_key}={env_map[truthy_key]!r}")
    mmap_env = env_map.get("LLAMA_ARG_MMAP", "").strip().lower()
    if mmap_env in _FALSY_ENV:
        violations.append(f"env LLAMA_ARG_MMAP={env_map['LLAMA_ARG_MMAP']!r}")

    if not violations:
        return []
    detail = ", ".join(violations)
    if not force:
        raise CohercerError(
            f"§7 Rule 6 guard refused MoE/Qwen4 launch ({detail}): "
            "mmap and lazy loading must stay enabled and MUL_MAT_ID claiming off "
            "(pass --force to override)."
        )
    return [f"§7 Rule 6 guard bypassed with --force ({detail})"]


def _resolve_serve_cpu_moe(
    args: argparse.Namespace,
    model_path: Path,
    ngl: int,
    ctx: int,
    kv_type: str,
    llama_server: Path | None = None,
    backend_so: Path | None = None,
    ubatch: int = 512,
    batch: int = 2048,
    xdna: bool | None = None,
    preset: dict[str, Any] | None = None,
    cache_ram_bytes: int = 0,
    ctx_checkpoints: int = 0,
    ngram_plan: "NgramSpecPlan | None" = None,
    spec_checkpoint_slots: int = 0,
) -> tuple[int | None, dict[str, Any] | None]:
    """Return (``--n-cpu-moe`` value to add, MoE preflight report or None for non-MoE).

    Passthrough ``-c``/``-ngl``/``-ctk``/``-ctv``/``-np``/``-ub``/``-b``/``-kvu``/``-lm``/
    ``-lzm``/``-nr``/``--no-host``/``--swa-full`` change the estimate because
    llama-server honors them over the cohercer defaults. ``ubatch``/``batch`` are the
    resolved serve micro-batch/logical batch: Vulkan compute scratch grows with both,
    so they size the GTT compute margin (WP-L3) and ``xdna`` is the resolved backend
    choice (``None`` probes the plugin). MoE presets (Inkling, Qwen4) refuse a no-fit
    launch unless ``--force``; unknown MoE GGUFs warn unless ``--strict-preflight``.
    ``--cpu-moe-layers`` selects an explicit expert-layer set instead of N; it is
    mutually exclusive with ``--n-cpu-moe``/``--cpu-moe`` passthrough and with any
    other ``-ot``/``LLAMA_ARG_OVERRIDE_TENSOR`` override (llama.cpp applies the
    first match, which the estimate cannot model).
    """
    cpu_moe_layers_spec = _cpu_moe_layers_from_args(args, preset)
    user_n = _user_cpu_moe_from_args(args.n_cpu_moe, args.extra_arg)
    if cpu_moe_layers_spec is not None and user_n is not None:
        raise CohercerError(
            "--cpu-moe-layers is mutually exclusive with --n-cpu-moe/-ncmoe/--cpu-moe; "
            "give one placement or the other."
        )
    layer_set = parse_cpu_moe_layers(cpu_moe_layers_spec) if cpu_moe_layers_spec is not None else None
    if layer_set is not None:
        # Any other -ot (argv or inherited env) can win over the emitted regex and
        # move tensors the layer-set estimate does not model.
        refuse_extra_tensor_overrides(args.extra_arg, os.environ)
    moe_cache_mib, moe_cache_share = resolve_moe_cache(
        preset,
        getattr(args, "moe_cache_mib", None),
        getattr(args, "moe_cache_cpu_share", None),
        extra_args=args.extra_arg,
        env=os.environ,
    )
    require_moe_cache_flags(llama_server, moe_cache_mib, preset=preset, cpu_share=moe_cache_share)
    extra = list(args.extra_arg)
    mtp_plan = resolve_mtp_settings(
        preset,
        getattr(args, "mtp", False),
        getattr(args, "spec_draft_n_max", None),
        extra_args=extra,
        env=os.environ,
    )
    mtp_kv_type = resolve_mtp_kv_type(extra, os.environ)
    try:
        eff_ctx = int(_last_flag_value(extra, ("-c", "--ctx-size"), str(ctx)))
        parallel = int(_last_flag_value(extra, ("-np", "--parallel"), str(args.parallel)))
        eff_ngl = int(_last_flag_value(extra, ("-ngl", "--gpu-layers", "--n-gpu-layers"), str(ngl)))
        ubatch = int(_last_flag_value(extra, ("-ub", "--ubatch-size"), str(ubatch)))
        batch = int(_last_flag_value(extra, ("-b", "--batch-size"), str(batch)))
    except ValueError as exc:
        raise CohercerError(f"Invalid integer in llama-server passthrough arguments: {exc}") from exc
    # llama-server: automatic slot count means 4 slots sharing one KV stream.
    kv_unified = parallel < 0
    if parallel < 0:
        parallel = 4
    unified_flags = [t for t in extra if t in ("-kvu", "--kv-unified", "-no-kvu", "--no-kv-unified")]
    if unified_flags:
        kv_unified = unified_flags[-1] in ("-kvu", "--kv-unified")
    default_lm = str(preset.get("load_mode") or "") if preset else ""
    if not default_lm:
        default_lm = os.environ.get("LLAMA_ARG_LOAD_MODE", "auto")
    load_mode = _last_flag_value(extra, ("-lm", "--load-mode"), default_lm)
    default_lzm = str(preset.get("lazy_mode") or "") if preset else ""
    if not default_lzm:
        default_lzm = os.environ.get("LLAMA_ARG_LAZY_MODE", "auto")
    lazy_mode = _last_flag_value(extra, ("-lzm", "--lazy-mode"), default_lzm)
    no_repack = any(t in ("-nr", "--no-repack") for t in extra) or bool(preset and preset.get("no_repack"))
    # WP-L1a: --mtp loads the MTP block and keeps its experts on the host.  A
    # passthrough --spec-type draft-mtp also loads it (upstream appends types).
    load_mtp = bool(preset and preset.get("load_mtp")) or mtp_plan.load_mtp
    no_host = "--no-host" in extra or _llama_env_truthy(os.environ.get("LLAMA_ARG_NO_HOST"))
    if args.assume_vulkan_nvfp4_scale:
        capable, reason = True, "--assume-vulkan-nvfp4-scale"
    else:
        capable, reason = probe_vulkan_nvfp4_scale(llama_server)
    kv_types = (
        _last_flag_value(extra, ("-ctk", "--cache-type-k"), kv_type),
        _last_flag_value(extra, ("-ctv", "--cache-type-v"), kv_type),
    )
    # Size K and V with the wider of the two types. llama.cpp cache types missing
    # from KV_BPE are all narrower than f16, so f16 is a safe upper bound.
    eff_kv = max(kv_types, key=lambda name: KV_BPE.get(name, KV_BPE["f16"]))
    if eff_kv not in KV_BPE:
        print(f"warning: MoE preflight sizes KV type {eff_kv!r} as f16.", file=sys.stderr)
        eff_kv = "f16"

    report: dict[str, Any] | None = None
    if model_path.is_file():
        try:
            report = run_moe_preflight(
                model_path,
                ctx=eff_ctx,
                kv_type=eff_kv,
                explicit_n=user_n,
                parallel=parallel,
                swa_full="--swa-full" in extra,
                ngl=eff_ngl,
                ubatch=ubatch,
                batch=batch,
                kv_unified=kv_unified,
                vulkan_nvfp4_scale=capable,
                # AUTO resolves to no mmap on this iGPU, so only an explicit mode maps the file.
                mmap=load_mode in ("mmap", "mmap+mlock"),
                no_host=no_host,
                xdna=xdna_backend_active(backend_so) if xdna is None else xdna,
                lazy_mode=lazy_mode,
                load_mtp=load_mtp,
                mtp_experts_cpu=mtp_plan.enabled,
                spec_n_max=_effective_spec_n_max(mtp_plan, load_mtp, ngram_plan),
                mtp_kv_type=mtp_kv_type,
                repack=not no_repack,
                moe_cache_mib=moe_cache_mib,
                cpu_moe_layers=layer_set,
                cache_ram_bytes=cache_ram_bytes,
                ctx_checkpoints=ctx_checkpoints,
                spec_host_bytes=ngram_plan.pool_bytes if ngram_plan else 0,
                spec_checkpoint_slots=spec_checkpoint_slots if ngram_plan and ngram_plan.enabled else 0,
            )
        except GgufMetadataError as exc:
            # Unreadable header: MoE presets fail closed; other models defer to llama-server.
            if preset and preset.get("moe") and not args.force:
                raise CohercerError(
                    f"MoE preflight failed ({exc}); refusing to launch {preset['name']} "
                    "without a fit estimate (pass --force to override)."
                )
            print(f"warning: MoE preflight skipped: {exc}", file=sys.stderr)
    if report is None or not report["applicable"]:
        return args.n_cpu_moe, None

    report["vulkan_probe"] = reason
    print(format_moe_preflight(report), file=sys.stderr)
    print(f"  probe: {reason}", file=sys.stderr)

    if not report["fits"]:
        if preset and preset.get("moe") and not args.force:
            if layer_set is not None:
                row = report["layer_set"]
                shortfall = max(row["gtt_short_bytes"], row["shared_short_bytes"])
                raise CohercerError(
                    f"Preflight MoE memory check failed for {preset['name']}: "
                    f"--cpu-moe-layers {format_layer_ranges(layer_set)} does not fit "
                    f"(GTT short {_fmt_gib(row['gtt_short_bytes'])}, shared RAM short "
                    f"{_fmt_gib(row['shared_short_bytes'])}, shortfall {_fmt_gib(shortfall)}). "
                    "Free memory, lower --ctx, or pass --force to override."
                )
            best = report["rows"][report["best_effort_n"]]
            shortfall = max(best["gtt_short_bytes"], best["shared_short_bytes"])
            raise CohercerError(
                f"Preflight MoE memory check failed for {preset['name']}: no --n-cpu-moe fits "
                f"(closest N={best['n_cpu_moe']}: GTT short {_fmt_gib(best['gtt_short_bytes'])}, "
                f"shared RAM short {_fmt_gib(best['shared_short_bytes'])}, shortfall {_fmt_gib(shortfall)}). "
                "Free memory, lower --ctx, or pass --force to override."
            )
        if args.strict_preflight and not args.force and not args.dry_run:
            raise CohercerError(
                "Preflight MoE memory check failed (--strict-preflight): the estimate does not fit live GTT "
                "and MemAvailable (table above). Close heavy applications, lower --ctx, or drop --strict-preflight."
            )
        print(
            "warning: the MoE estimate does not fit; launching may still work but can swap or OOM"
            + (" (a real --strict-preflight serve would refuse)." if args.strict_preflight and not args.force else "."),
            file=sys.stderr,
        )
    if layer_set is not None:
        # -ot is emitted from the layer set; never add --n-cpu-moe alongside it.
        return None, report
    if user_n is not None:
        return args.n_cpu_moe, report
    chosen = report["selected_n"] if report["selected_n"] is not None else report["best_effort_n"]
    return chosen or None, report


def _ngram_plan_json(plan: "NgramSpecPlan", charged_bytes: int = 0) -> dict[str, Any]:
    """The ``ngram_spec`` block of the serve/preflight plan JSON."""
    return {
        "enabled": plan.enabled,
        "source": plan.source,
        "supported": plan.supported,
        "spec_type": NGRAM_SPEC_TYPE if plan.enabled else None,
        "n_match": plan.n_match if plan.enabled else None,
        "n_min": plan.n_min if plan.enabled else None,
        "n_max": plan.n_max if plan.enabled else None,
        "emitted_args": list(plan.emit_args),
        "user_spec_flags": list(plan.user_spec_flags),
        "pool_bytes": plan.pool_bytes,
        "charged_bytes": int(charged_bytes),
        "notice": plan.notice,
    }


def _effective_spec_n_max(
    mtp_plan: "MtpPlan", load_mtp: bool, ngram_plan: "NgramSpecPlan | None"
) -> int:
    """Speculation depth that sizes recurrent rollback state (n_rs_seq).

    llama.cpp enables recurrent replay only for draft-model types such as
    draft-mtp (common/common.h need_n_rs_seq); ngram-mod leaves n_rs_seq at 0,
    so it adds no depth here. Its per-slot host rollback checkpoint is charged
    separately. ``ngram_plan`` is kept for call-site symmetry.
    """
    del ngram_plan
    return mtp_plan.n_max if load_mtp else 0


def cmd_preflight(args: argparse.Namespace) -> int:
    """Header-only MoE estimate; exit 0 if it fits (or not MoE), 2 if it does not."""
    model_path, preset = resolve_model_and_preset(
        model_arg=args.model,
        preset_arg=args.preset,
        models_dirs=discover_models_dirs(),
    )
    ctx = args.ctx if args.ctx is not None else (int(preset["ctx"]) if preset else 16384)
    kv_type = args.kv_type if args.kv_type is not None else (str(preset["kv_type"]) if preset else "q8_0")
    ubatch = args.ubatch
    if ubatch is None:
        ubatch = int(preset["ubatch"]) if preset and preset.get("ubatch") is not None else 512
    batch = getattr(args, "batch", None)
    if batch is None:
        batch = int(preset["batch"]) if preset and preset.get("batch") is not None else 2048
    # Model the same backend choice serve makes: --no-xdna and the preset's xdna
    # key turn it off, otherwise the selected plugin must exist and not be disabled.
    xdna_wanted = not args.no_xdna and not (preset and preset.get("xdna") is False)
    toolchain_notices: list[str] = []
    server, backend_so = select_serve_toolchain(
        preset, get_repo_root(), notices=toolchain_notices, load_xdna=xdna_wanted
    )
    if args.assume_vulkan_nvfp4_scale:
        capable, reason = True, "--assume-vulkan-nvfp4-scale"
    else:
        # Probe exactly the tree the user names, even if it has no llama-server built.
        if args.llama_dir:
            server = Path(args.llama_dir).expanduser() / "llama-server"
        capable, reason = probe_vulkan_nvfp4_scale(server)
    # Model the same backend choice serve makes: --no-xdna and the preset's xdna
    # key turn it off, otherwise the selected plugin must exist and not be disabled.
    xdna = xdna_wanted and xdna_backend_active(backend_so)
    load_mode = str(preset.get("load_mode", "auto")) if preset else "auto"
    lazy_mode = str(preset.get("lazy_mode", "auto")) if preset else "auto"
    mtp_plan = resolve_mtp_settings(
        preset,
        getattr(args, "mtp", False),
        getattr(args, "spec_draft_n_max", None),
        extra_args=getattr(args, "extra_arg", None),
        env=os.environ,
    )
    load_mtp = (bool(preset.get("load_mtp", False)) if preset else False) or mtp_plan.load_mtp
    ngram_plan = resolve_ngram_spec(
        preset,
        getattr(args, "ngram_spec", None),
        getattr(args, "mtp", False),
        llama_server=server,
        extra_args=getattr(args, "extra_arg", None),
        env=os.environ,
    )
    repack = not bool(preset.get("no_repack", False)) if preset else True
    moe_cache_mib, moe_cache_share = resolve_moe_cache(
        preset,
        getattr(args, "moe_cache_mib", None),
        getattr(args, "moe_cache_cpu_share", None),
        extra_args=getattr(args, "extra_arg", None),
        env=os.environ,
    )
    require_moe_cache_flags(server, moe_cache_mib, preset=preset, cpu_share=moe_cache_share)
    cache_ram_plan = resolve_cache_ram(
        preset,
        getattr(args, "cache_ram", None),
        llama_server=server,
        extra_args=getattr(args, "extra_arg", None),
        env=os.environ,
    )
    ctx_checkpoints = resolve_ctx_checkpoints(
        preset, extra_args=getattr(args, "extra_arg", None), env=os.environ
    )
    explicit_n = _user_cpu_moe_from_args(args.n_cpu_moe, [])
    cpu_moe_layers_spec = _cpu_moe_layers_from_args(args, preset)
    if cpu_moe_layers_spec is not None and explicit_n is not None:
        raise CohercerError(
            "--cpu-moe-layers is mutually exclusive with --n-cpu-moe/--cpu-moe; "
            "give one placement or the other."
        )
    layer_set = parse_cpu_moe_layers(cpu_moe_layers_spec) if cpu_moe_layers_spec is not None else None
    if layer_set is not None:
        refuse_extra_tensor_overrides(getattr(args, "extra_arg", None), os.environ)
    placement = dict(
        parallel=args.parallel,
        ngl=args.ngl if args.ngl is not None else (int(preset["ngl"]) if preset else None),
        vulkan_nvfp4_scale=capable,
        mmap=load_mode in ("mmap", "mmap+mlock"),
        no_host=args.no_host,
        ubatch=ubatch,
        batch=batch,
        xdna=xdna,
        lazy_mode=lazy_mode,
        load_mtp=load_mtp,
        mtp_experts_cpu=mtp_plan.enabled,
        spec_n_max=_effective_spec_n_max(mtp_plan, load_mtp, ngram_plan),
        mtp_kv_type=resolve_mtp_kv_type(getattr(args, "extra_arg", None), os.environ),
        repack=repack,
    )
    report = run_moe_preflight(
        model_path,
        ctx=ctx,
        kv_type=kv_type,
        explicit_n=explicit_n,
        moe_cache_mib=moe_cache_mib,
        cpu_moe_layers=layer_set,
        cache_ram_bytes=cache_ram_plan.bytes,
        ctx_checkpoints=ctx_checkpoints,
        spec_host_bytes=ngram_plan.pool_bytes,
        spec_checkpoint_slots=args.parallel if ngram_plan.enabled else 0,
        **placement,
    )
    if report["applicable"]:
        report["vulkan_probe"] = reason
        report["cache_ram_source"] = cache_ram_plan.source
        report["ngram_spec"] = _ngram_plan_json(ngram_plan, report.get("spec_total_bytes", 0))
        if not xdna:
            report.setdefault("notes", []).append(
                "ggml-xdna backend is not modeled: --no-xdna, the preset xdna=false key, "
                "or an unavailable plugin disables XDNA_Host placement."
            )
        if getattr(args, "pair_search", False):
            gguf = read_gguf_model_tensors(model_path)
            report["pair_search"] = compute_moe_pair_search(
                gguf, ctx=ctx, kv_type=kv_type, gtt_target_bytes=GTT_STOP_BYTES, **placement
            )
    report["llama_server"] = str(server) if server is not None else None
    report["toolchain_notices"] = list(toolchain_notices)
    if args.json:
        print(json.dumps(report, indent=2))
    elif report["applicable"]:
        print(format_moe_preflight(report))
        print(f"  probe: {reason}")
        pairs = report.get("pair_search")
        if pairs is not None:
            print(f"  K-C1 grid, feasible (N, --moe-cache-mib) pairs at a {_fmt_gib(GTT_STOP_BYTES)} GTT target:")
            if pairs:
                for pair in pairs:
                    print(
                        f"    N={pair['n_cpu_moe']:<3} cache={pair['moe_cache_mib']:>4} MiB "
                        f"GTT need {_fmt_gib(pair['gtt_need_bytes'])}"
                    )
            else:
                print("    none: every K-C1 cell exceeds the GTT target")
        for note in toolchain_notices:
            print(f"  NOTE: {note}")
    else:
        print(f"{model_path.name}: no MoE expert tensors; --n-cpu-moe does not apply (see ctx-budget).")
        for note in toolchain_notices:
            print(f"  NOTE: {note}")
    return 0 if not report["applicable"] or report["fits"] else 2


def _dense_guard_needs(
    model_path: Path,
    ngl: int,
    ctx: int,
    kv_type: str,
    mem_avail: int | None,
    *,
    vulkan_host: bool = False,
    prompt_cache_bytes: int = 0,
    ctx_checkpoint_bytes: int = 0,
) -> tuple[int, int]:
    """Return (gtt_need_bytes, anon_need_bytes) for dense modes via ctx_budget.

    ``vulkan_host`` charges the CPU-side layer weights to GTT (Vulkan_Host);
    otherwise they are anonymous RAM (``--no-host``). ``prompt_cache_bytes`` /
    ``ctx_checkpoint_bytes`` are llama-server's lifetime host cache and are
    charged to the anonymous need.
    """
    if not model_path.is_file():
        return 0, prompt_cache_bytes + ctx_checkpoint_bytes
    try:
        gguf_meta = parse_gguf_metadata(model_path)
    except CohercerError:
        return 0, prompt_cache_bytes + ctx_checkpoint_bytes
    budget = compute_ctx_budget(
        gguf_meta,
        ngl=ngl,
        kv_types=(kv_type,),
        tiers=(ctx,),
        mem_available_bytes=mem_avail,
        vulkan_host=vulkan_host,
        prompt_cache_bytes=prompt_cache_bytes,
        ctx_checkpoint_bytes=ctx_checkpoint_bytes,
    )
    tiers = budget["evaluations"][kv_type]["tiers"]
    if not tiers:
        return 0, 0
    row = tiers[0]
    gtt_need = int(row["gpu_gtt_bytes"])
    anon_need = max(int(row["uma_total_bytes"]) - gtt_need, 0)
    return gtt_need, anon_need


def dense_offload_warning(
    model_path: str | Path,
    ngl: int,
    ctx: int,
    kv_type: str,
) -> str | None:
    """V3-P1 dry-run check: warn when a dense model fits in GTT but leaves layers off it.

    Uses ``compute_ctx_budget`` at ``block_count + 1`` (llama.cpp's "all layers"
    ngl). Returns a warning string, or ``None`` when the header is unreadable,
    the launch already covers every cache slot, or the model does not fit in GTT.
    """
    p = Path(model_path)
    if not p.is_file():
        return None
    try:
        gguf_meta = parse_gguf_metadata(p)
    except CohercerError:
        return None
    meta = gguf_meta["metadata"]
    arch = str(meta.get("general.architecture", "llama"))
    block_count = int(meta.get(f"{arch}.block_count", 0) or 0)
    if block_count <= 0:
        return None
    full_ngl = block_count + 1
    if int(ngl) >= full_ngl:
        return None
    budget = compute_ctx_budget(
        gguf_meta, ngl=full_ngl, kv_types=(kv_type,), tiers=(ctx,)
    )
    tiers = budget["evaluations"][kv_type]["tiers"]
    if not tiers or tiers[0]["gtt_headroom_bytes"] is None or tiers[0]["gtt_headroom_bytes"] < 0:
        return None
    row = tiers[0]
    return (
        f"dense offload: --ngl {ngl} leaves {full_ngl - int(ngl)} of {full_ngl} cache slots off the GPU, "
        f"but all {full_ngl} fit in GTT at ctx={ctx} ({kv_type}, {_fmt_gib(row['gpu_gtt_bytes'])} estimated). "
        f"Plain Vulkan prefills much faster at --ngl {full_ngl} (see --preset 9b)."
    )


def explain_guard_refusal(
    reason: str,
    refusal: Any,
    *,
    label: str,
    mem_avail: int | None,
    gtt_need: int,
    anon_need: int,
    hot_cpu_file: int,
    cache_ram_bytes: int = 0,
    ctx_checkpoints: int = 0,
    checkpoint_each_bytes: int = 0,
    spec_host_bytes: int = 0,
    parallel: int = 1,
    margin: int = GUARD_MARGIN_BYTES,
) -> str:
    """Refusal text that names each budget component and the knob that closes the gap.

    The §7.1 gate needs ``MemAvailable >= gtt + anon + hot + 2 x margin`` (the
    1 GiB margin is taken once inside ``scope_phys`` and once in the floor, and
    ``anon`` carries its own 0.5 GiB RAM margin).  ``--n-cpu-moe`` cannot close
    the gap: moving experts to the CPU moves bytes from ``gtt`` to ``hot``.
    """
    shortfall = int(getattr(refusal, "shortfall_bytes", 0) or 0)
    ckpt_total = checkpoint_each_bytes * max(int(ctx_checkpoints), 0) * max(int(parallel), 1)
    other_anon = max(anon_need - cache_ram_bytes - ckpt_total - spec_host_bytes - MOE_RAM_MARGIN_BYTES, 0)
    parts = [
        f"{label} budget (live MemAvailable "
        f"{_fmt_gib(mem_avail) if mem_avail is not None else 'unreadable'}): "
        f"GTT need {_fmt_gib(gtt_need)} + free margin {_fmt_gib(margin)} leave scope_phys "
        f"{_fmt_gib(int(getattr(refusal, 'scope_phys_bytes', 0)))}; the floor "
        f"{_fmt_gib(int(getattr(refusal, 'required_floor_bytes', 0)))} = anonymous RAM "
        f"{_fmt_gib(anon_need)} [--cache-ram {_fmt_gib(cache_ram_bytes)}, "
        f"{int(ctx_checkpoints)} ctx-checkpoints x {max(int(parallel), 1)} slot x "
        f"{_fmt_mib(checkpoint_each_bytes)} = {_fmt_gib(ckpt_total)}, "
        f"speculation {_fmt_gib(spec_host_bytes)}, RAM margin {_fmt_gib(MOE_RAM_MARGIN_BYTES)}, "
        f"KV/other {_fmt_gib(other_anon)}] + hot CPU file {_fmt_gib(hot_cpu_file)} + margin "
        f"{_fmt_gib(margin)}."
    ]
    knobs: list[str] = []
    remaining = shortfall
    if checkpoint_each_bytes > 0 and ctx_checkpoints > 0 and remaining > 0:
        per_count = checkpoint_each_bytes * max(int(parallel), 1)
        drop = min(int(ctx_checkpoints), -(-remaining // per_count))
        knobs.append(
            f"--extra-arg=--ctx-checkpoints={int(ctx_checkpoints) - drop} "
            f"(frees {_fmt_gib(drop * per_count)})"
        )
        remaining -= drop * per_count
    if cache_ram_bytes > 0 and remaining > 0:
        take = min(cache_ram_bytes, remaining)
        knobs.append(
            f"--cache-ram {max((cache_ram_bytes - take) // _MIB, 0)} (frees {_fmt_gib(take)})"
        )
        remaining -= take
    advice: list[str] = []
    if knobs:
        advice.append("shrink " + " and ".join(knobs))
    advice.append(f"or free {_fmt_gib(max(shortfall, 0))} of MemAvailable")
    advice.append(
        "raising --n-cpu-moe does not help (it moves bytes from GTT need to the hot CPU file)"
    )
    return f"{reason} " + " ".join(parts) + " To fit: " + "; ".join(advice) + "."


def _moe_guard_needs(
    moe_report: dict[str, Any] | None,
    n_cpu_moe: int | None,
) -> tuple[int, int, int]:
    """Return (gtt_need, anon_need, hot_cpu_file) bytes from a MoE preflight report."""
    if not moe_report or not moe_report.get("rows"):
        return 0, MOE_RAM_MARGIN_BYTES, 0
    rows = moe_report["rows"]
    layer_row = moe_report.get("layer_set")
    if layer_row is not None:
        row = layer_row
    else:
        if n_cpu_moe == CPU_MOE_ALL:
            idx = len(rows) - 1
        elif n_cpu_moe is not None:
            idx = min(max(int(n_cpu_moe), 0), len(rows) - 1)
        elif moe_report.get("selected_n") is not None:
            idx = int(moe_report["selected_n"])
        else:
            idx = int(moe_report.get("best_effort_n", 0))
        row = rows[idx]
    anon_need = row["anon_need_bytes"] if "anon_need_bytes" in row else row["ram_need_bytes"]
    return (
        int(row["gtt_need_bytes"]),
        int(anon_need),
        int(row.get("hot_cpu_file_bytes", row.get("file_backed_bytes", 0))),
    )


def warm_experts_command(
    model_path: str | Path,
    *,
    layer_spec: str | None = None,
    n_cpu_moe: int | None = None,
    mtp_layer: int | None = None,
    health_url: str = "",
) -> list[str] | None:
    """Return the ``warm_ranges.py`` argv for the served CPU expert set, or ``None``.

    ``layer_spec`` is an explicit ``--cpu-moe-layers`` spec and wins over
    ``n_cpu_moe``; it warms exactly that set (``-ot`` keeps exactly those expert
    rows in the CPU buffer). ``mtp_layer`` is a separate, additional ``-ot`` for
    the MTP block, so it is warmed alongside either selection when MTP experts
    are CPU-resident. ``n_cpu_moe`` is the already-resolved effective N, where
    ``CPU_MOE_ALL`` means every trunk MoE block.

    K-W1: pass ``--skip-resident`` so the helper's ``mincore`` scan omits pages
    the server already faulted in. Re-reading resident expert pages costs USB
    bandwidth and charges them against the scope's warm-up headroom again.
    """
    script = Path(__file__).resolve().parent / "warm_ranges.py"
    head = ["python3", str(script), str(model_path)]
    tail = ["--skip-resident"] + (["--wait-health", health_url] if health_url else [])
    mtp_args = ["--mtp-layer", str(int(mtp_layer))] if mtp_layer is not None else []
    if layer_spec:
        layers = parse_cpu_moe_layers(layer_spec)
        if not layers:
            return None
        return head + ["--layers", format_layer_ranges(layers)] + mtp_args + tail
    if not n_cpu_moe or int(n_cpu_moe) <= 0:
        return None
    return head + ["--n-cpu-moe", str(int(n_cpu_moe))] + mtp_args + tail


def _warm_moe_block_count(
    model_path: str | Path,
    moe_report: dict[str, Any] | None,
) -> int:
    """MoE block count for a CPU-MoE-all warm-up, from the preflight report or GGUF header."""
    if moe_report and moe_report.get("block_count"):
        return int(moe_report["block_count"])
    try:
        meta = read_gguf_model_tensors(model_path)["metadata"]
    except (CohercerError, OSError):
        return 0
    arch = str(meta.get("general.architecture", "llama"))
    return int(meta.get(f"{arch}.block_count", 0) or 0)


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
    profile = args.profile if args.profile is not None else (preset["profile"] if preset else "auto")
    alias = args.alias if args.alias is not None else (str(preset["alias"]) if preset else model_path.stem)
    moe_cache_mib, moe_cache_cpu_share = resolve_moe_cache(
        preset,
        getattr(args, "moe_cache_mib", None),
        getattr(args, "moe_cache_cpu_share", None),
        extra_args=args.extra_arg,
        env=os.environ,
    )
    mtp_plan = resolve_mtp_settings(
        preset,
        getattr(args, "mtp", False),
        getattr(args, "spec_draft_n_max", None),
        extra_args=args.extra_arg,
        env=os.environ,
    )

    ctx_force_above = preset.get("ctx_force_above") if preset else None
    if ctx_force_above is not None and ctx > int(ctx_force_above) and not args.force:
        raise CohercerError(
            f"Context size {ctx} exceeds {preset['name']} limit {ctx_force_above} (pass --force to override)."
        )

    tuning = resolve_serve_tuning(args, preset)
    ubatch, batch = tuning["ubatch"], tuning["batch"]
    load_xdna = tuning["xdna"]

    notices: list[str] = []
    guard_warnings: list[str] = []
    if not mtp_plan.enabled and getattr(args, "spec_draft_n_max", None) is not None:
        notices.append("--spec-draft-n-max only applies with --mtp (or a preset mtp_experts_cpu=true); ignored.")
    if mtp_plan.enabled and mtp_plan.emit_spec_type and mtp_plan.spec_types:
        notices.append(
            f"--mtp appends {MTP_SPEC_TYPE} to the passthrough --spec-type list "
            f"({', '.join(mtp_plan.spec_types)}); llama-server accumulates types, so both run."
        )
    llama_server, backend_so = select_serve_toolchain(
        preset, repo_root, notices=notices, load_xdna=load_xdna
    )
    # Host prompt cache and context checkpoints: both are anonymous RAM for the
    # whole server run, so they are resolved before any preflight or guard runs.
    cache_ram_plan = resolve_cache_ram(
        preset,
        getattr(args, "cache_ram", None),
        llama_server=llama_server,
        extra_args=args.extra_arg,
        env=os.environ,
    )
    ctx_checkpoints = resolve_ctx_checkpoints(
        preset, extra_args=args.extra_arg, env=os.environ
    )
    ngram_plan = resolve_ngram_spec(
        preset,
        getattr(args, "ngram_spec", None),
        getattr(args, "mtp", False),
        llama_server=llama_server,
        extra_args=args.extra_arg,
        env=os.environ,
    )
    serve_load_mtp = (bool(preset.get("load_mtp", False)) if preset else False) or mtp_plan.load_mtp
    spec_depth = _effective_spec_n_max(mtp_plan, serve_load_mtp, ngram_plan)
    try:
        serve_parallel = max(
            int(_last_flag_value(args.extra_arg or [], ("-np", "--parallel"), str(args.parallel))), 1
        )
    except ValueError as exc:
        raise CohercerError(f"Invalid --parallel value: {exc}") from exc
    # --ctx-checkpoints is a per-slot maximum, so the total scales with slots.
    checkpoint_each_bytes, ctx_checkpoint_bytes = ctx_checkpoint_budget(
        model_path, kv_type, ctx_checkpoints * serve_parallel,
        swa_full=_extra_has_flag(args.extra_arg, "--swa-full"),
        spec_n_max=spec_depth,
    )
    cache_ram_bytes = cache_ram_plan.bytes
    # n-gram speculation: the ngram-mod hash table plus one rollback checkpoint
    # per slot (slot.spec_ckpt), held even with --ctx-checkpoints 0.
    spec_each_bytes = checkpoint_each_bytes or ctx_checkpoint_budget(
        model_path, kv_type, 1,
        swa_full=_extra_has_flag(args.extra_arg, "--swa-full"),
        spec_n_max=spec_depth,
    )[0]
    ngram_host_bytes = (
        ngram_plan.pool_bytes + spec_each_bytes * serve_parallel if ngram_plan.enabled else 0
    )
    if ngram_plan.notice:
        notices.append(ngram_plan.notice)
    elif ngram_plan.enabled and ngram_plan.emit_args:
        notices.append(
            f"n-gram speculation: llama-server {' '.join(ngram_plan.emit_args)} "
            f"({ngram_plan.source}); charged {_fmt_mib(ngram_host_bytes)} to RAM need "
            f"(ngram-mod table {_fmt_mib(ngram_plan.pool_bytes)} + {serve_parallel} rollback "
            f"checkpoint(s) x {_fmt_mib(spec_each_bytes)}). Run 20: 1.21x aggregate decode on a real "
            "agent trace, worst rows 0.79x, but the row 24 quality check found 6 vs 1 clear "
            "non-argmax tokens against the no-speculation baseline (default off; opt-in only)."
        )
    if cache_ram_plan.mib is not None:
        notices.append(
            f"host prompt cache: llama-server --cache-ram {cache_ram_plan.mib} MiB "
            f"({_fmt_gib(cache_ram_bytes)}, {cache_ram_plan.source}); charged to RAM need "
            "(upstream default is 8192 MiB)."
        )
    if ctx_checkpoint_bytes:
        notices.append(
            f"context checkpoints: up to {ctx_checkpoints} per slot x {serve_parallel} slot(s) x "
            f"{_fmt_mib(checkpoint_each_bytes)} = {_fmt_gib(ctx_checkpoint_bytes)} of anonymous "
            "RAM for the whole run (llama-server --ctx-checkpoints)."
        )
    moe_mode = is_moe_model_mode(preset, model_path)
    user_no_host = _extra_has_flag(args.extra_arg, "--no-host") or _llama_env_truthy(
        os.environ.get("LLAMA_ARG_NO_HOST")
    )
    # Dense presets without ggml-xdna have no XDNA_Host (RAM) for the CPU-list
    # layers, so stock Vulkan would park them in Vulkan_Host, a pinned GTT
    # buffer. Default to llama-server --no-host (anonymous RAM) instead.
    auto_no_host = (
        bool(preset and not preset.get("moe") and not load_xdna)
        and not bool(getattr(args, "allow_vulkan_host", False))
    )
    no_host = user_no_host or auto_no_host
    # With ggml-xdna the CPU-list weights go to XDNA_Host (RAM), which the dense
    # estimate already counts as anonymous memory; Vulkan_Host only applies off
    # the XDNA path.
    dense_vulkan_host = not moe_mode and not no_host and not load_xdna
    if auto_no_host:
        notices.append(
            "dense preset without ggml-xdna: appending llama-server --no-host so CPU-resident "
            "layers use anonymous RAM instead of the pinned Vulkan_Host GTT buffer "
            "(pass --allow-vulkan-host to keep the old placement)."
        )
    cpu_moe_layers_spec = _cpu_moe_layers_from_args(args, preset)
    if cpu_moe_layers_spec is not None:
        parse_cpu_moe_layers(cpu_moe_layers_spec)
        if _user_cpu_moe_from_args(args.n_cpu_moe, args.extra_arg) is not None:
            raise CohercerError(
                "--cpu-moe-layers is mutually exclusive with --n-cpu-moe/-ncmoe/--cpu-moe; "
                "give one placement or the other."
            )
    requires_mmap = bool(preset and preset.get("requires_mmap"))
    if moe_mode or requires_mmap:
        guard_warnings.extend(
            check_moe_load_guard(args.extra_arg, os.environ, force=bool(args.force))
        )

    if moe_mode:
        n_cpu_moe, moe_report = _resolve_serve_cpu_moe(
            args, model_path, ngl=ngl, ctx=ctx, kv_type=kv_type, llama_server=llama_server,
            backend_so=backend_so, ubatch=ubatch, batch=batch,
            xdna=load_xdna and xdna_backend_active(backend_so),
            preset=preset,
            cache_ram_bytes=cache_ram_bytes,
            ctx_checkpoints=ctx_checkpoints,
            ngram_plan=ngram_plan,
            spec_checkpoint_slots=serve_parallel,
        )
    else:
        # Non-MoE model modes (Qwen presets, dense GGUFs): skip the expert-aware
        # preflight entirely and keep the dense serve memory check below. The user
        # CPU-MoE flag is still validated and passed through to llama-server.
        _user_cpu_moe_from_args(args.n_cpu_moe, args.extra_arg)
        n_cpu_moe, moe_report = args.n_cpu_moe, None

    # WP-L1a: the MTP block index is the model's trunk layer count, never a
    # hard-coded 40. Take it from the preflight report (moe_place._layer_counts:
    # block_count - nextn_predict_layers).
    mtp_layer: int | None = None
    if mtp_plan.enabled:
        if moe_report is not None and moe_report.get("n_layer") is not None:
            mtp_layer = int(moe_report["n_layer"])
        else:
            raise CohercerError(
                "--mtp needs the MoE preflight's n_layer to place the MTP experts; "
                "the model header was not read. Pass a readable GGUF --model."
            )

    if not moe_mode:
        offload_warning = dense_offload_warning(model_path, ngl=ngl, ctx=ctx, kv_type=kv_type)
        if offload_warning:
            print(f"warning: {offload_warning}", file=sys.stderr)
            notices.append(offload_warning)

    # MoE modes use the expert-aware preflight above; the dense check below would
    # count CPU-kept experts against GTT.
    if not moe_mode and not args.dry_run and not args.force:
        check_serve_memory_preflight(
            model_path=model_path,
            ngl=ngl,
            ctx=ctx,
            kv_type=kv_type,
            vulkan_host=dense_vulkan_host,
            prompt_cache_bytes=cache_ram_bytes + ngram_host_bytes,
            ctx_checkpoint_bytes=ctx_checkpoint_bytes,
        )

    if load_xdna and not backend_so.is_file() and not args.dry_run:
        hint = "./cohercer install"
        if backend_so.parent.name == "build-v3":
            hint += " --llama-dir ~/llama.cpp-inkling --build-dir ggml-xdna/build-v3"
        raise CohercerError(f"Backend plugin not found at {backend_so}; run {hint} first.")

    if llama_server is None:
        if args.dry_run:
            llama_server = Path("llama-server")
        else:
            raise CohercerError("llama-server binary not found; set LLAMA_CPP_DIR or add llama-server to PATH.")

    # Non-MoE modes skip _resolve_serve_cpu_moe, so refuse an unsupported cache flag here too.
    require_moe_cache_flags(llama_server, moe_cache_mib, preset=preset, cpu_share=moe_cache_cpu_share)

    load_mode_arg = str(preset["load_mode"]) if (preset and preset.get("load_mode") is not None) else None
    lazy_mode_arg = str(preset["lazy_mode"]) if (preset and preset.get("lazy_mode") is not None) else None
    no_repack_arg = bool(preset and preset.get("no_repack"))
    fit_arg = str(preset["fit"]) if (preset and preset.get("fit") is not None) else ("off" if moe_mode else None)

    # WP-O5: KV slot persistence is off unless --slot-dir (or a preset slot_dir) is set.
    slot_dir: Path | None = None
    slot_ctx_checkpoints: int | None = None
    resolved_slot_dir = resolve_slot_dir(getattr(args, "slot_dir", None), preset)
    # A preset-pinned checkpoint count is always emitted (it is charged to the
    # RAM budget), unless the user sets it via passthrough or the env var.
    if preset and preset.get("ctx_checkpoints") is not None:
        user_ctxcp = any(
            token.partition("=")[0] in CTX_CHECKPOINT_FLAGS for token in (args.extra_arg or [])
        ) or bool(os.environ.get(CTX_CHECKPOINT_ENV, "").strip())
        # A value equal to the upstream default is only emitted with --slot-dir,
        # so stock launches stay byte-identical (WP-O5).
        preset_ctxcp = int(preset["ctx_checkpoints"])
        if not user_ctxcp and (
            preset_ctxcp != CTX_CHECKPOINTS_DEFAULT or resolved_slot_dir is not None
        ):
            slot_ctx_checkpoints = preset_ctxcp
    if resolved_slot_dir is not None:
        quota_mib = int(getattr(args, "slot_quota_mib", SLOT_QUOTA_MIB_DEFAULT))
        if quota_mib < 0:
            raise CohercerError(f"--slot-quota-mib must be non-negative, got {quota_mib}")
        if args.dry_run:
            # Validate without creating or pruning anything.
            slot_dir = check_slot_dir(resolved_slot_dir)
            notices.append(
                f"slot persistence: {slot_dir} (quota {quota_mib} MiB; created on launch)"
            )
        else:
            running_pid, running_meta = _read_server_state(state_dir)
            if running_pid is not None and _pid_is_alive(running_pid):
                existing_port = running_meta.get("port") if running_meta else None
                raise CohercerError(
                    f"llama-server is already running (PID {running_pid}, port={existing_port}). "
                    f"Run './cohercer stop' first."
                )
            slot_dir, pruned = ensure_slot_dir(resolved_slot_dir, quota_mib * _MIB)
            if pruned:
                notices.append(
                    f"slot quota: removed {len(pruned)} old slot file(s) from {slot_dir}"
                )
        # slot_ctx_checkpoints was resolved above from the preset (user wins).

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
        ubatch=ubatch,
        batch=batch,
        parallel=args.parallel,
        webui=not args.no_webui,
        extra_args=args.extra_arg,
        n_cpu_moe=n_cpu_moe,
        cpu_moe_layers=cpu_moe_layers_spec,
        threads=tuning["threads"],
        threads_batch=tuning["threads_batch"],
        cpu_affinity=tuning["cpu_affinity"],
        flash_attn=tuning["flash_attn"],
        xdna=load_xdna,
        moe=moe_mode,
        load_mode=load_mode_arg,
        lazy_mode=lazy_mode_arg,
        no_repack=no_repack_arg,
        no_host=no_host,
        fit=fit_arg,
        allow_mlock=bool(args.force and (moe_mode or requires_mmap)),
        op_offload=(preset.get("op_offload") if preset else None),
        moe_cache_mib=moe_cache_mib,
        moe_cache_cpu_share=moe_cache_cpu_share,
        cache_ram_mib=cache_ram_plan.mib if cache_ram_plan.emit else None,
        slot_save_path=slot_dir,
        ctx_checkpoints=slot_ctx_checkpoints,
        mtp_experts_cpu=mtp_plan.enabled,
        mtp_layer=mtp_layer,
        spec_draft_n_max=mtp_plan.n_max,
        spec_args=ngram_plan.emit_args,
        env=os.environ,
        xdna_env=(preset.get("xdna_env") if preset else None),
    )
    if moe_mode or requires_mmap:
        guard_warnings.extend(
            check_moe_load_guard(None, plan["env"], force=bool(args.force))
        )
    notices.extend(_xdna_env_notices(load_xdna, plan["env"]))
    notices.extend(guard_warnings)

    # §7.1 launch guard integration
    guard = _load_sibling_module("launch_guard")
    mem_avail = read_mem_available_bytes()
    uma_budget = DEFAULT_UMA_BUDGET_BYTES
    swap_max = DEFAULT_GUARD_SWAP_BYTES if getattr(args, "guard_swap", None) is None else int(args.guard_swap)
    gtt_charged = bool(preset.get("gtt_charged", GTT_CHARGED_DEFAULT)) if preset else GTT_CHARGED_DEFAULT
    is_moe_preset = bool(preset and preset.get("moe"))
    guard_strict = bool(getattr(args, "guard_strict", False))
    guard_calibrate = bool(getattr(args, "guard_calibrate", False))

    if moe_mode:
        gtt_need, anon_need, hot_cpu_file = _moe_guard_needs(moe_report, n_cpu_moe)
        # The MoE report already charges the host prompt cache and checkpoints;
        # a report-less fallback (no expert tensors / unreadable header) does not.
        if moe_report is None:
            anon_need += cache_ram_bytes + ctx_checkpoint_bytes + ngram_host_bytes
    else:
        gtt_need, anon_need = _dense_guard_needs(
            model_path, ngl=ngl, ctx=ctx, kv_type=kv_type, mem_avail=mem_avail,
            vulkan_host=dense_vulkan_host,
            prompt_cache_bytes=cache_ram_bytes + ngram_host_bytes,
            ctx_checkpoint_bytes=ctx_checkpoint_bytes,
        )
        hot_cpu_file = 0

    def _explain_refusal(refusal: Any, label: str) -> str:
        return explain_guard_refusal(
            refusal.reason,
            refusal,
            label=label,
            mem_avail=mem_avail,
            gtt_need=gtt_need,
            anon_need=anon_need,
            hot_cpu_file=hot_cpu_file,
            # The preflight report sized the checkpoints the guard actually charged.
            cache_ram_bytes=cache_ram_bytes,
            ctx_checkpoints=ctx_checkpoints,
            checkpoint_each_bytes=int(
                (moe_report or {}).get("ctx_checkpoint_each_bytes") or checkpoint_each_bytes
            ),
            spec_host_bytes=ngram_host_bytes,
            parallel=serve_parallel,
            margin=GUARD_MARGIN_BYTES,
        )

    if guard_calibrate:
        if is_moe_preset and not args.force:
            # Calibration relaxes the cgroup limits, not the §7.1 live-memory gate.
            if mem_avail is None:
                raise CohercerError(
                    "Launch guard refused: live MemAvailable is unreadable; cannot verify §7.1 gate "
                    "(pass --force to override)."
                )
            gate = guard.scope_limits(
                uma_budget, gtt_need, mem_avail, anon_need, hot_cpu_file,
                margin=GUARD_MARGIN_BYTES, gtt_charged=gtt_charged, swap_max=swap_max,
            )
            if not gate.ok:
                label = preset["name"] if preset else "dense"
                raise CohercerError(
                    f"Launch guard refused ({label}, calibrate): "
                    + _explain_refusal(gate, label)
                )
        limits = guard.calibration_limits(uma_budget, swap_max=swap_max)
        warn_msg = (
            "warning: --guard-calibrate launches with MemoryHigh=infinity (unbounded soft limit); "
            f"MemoryMax={limits.memory_max_bytes} is the only cap."
        )
        print(warn_msg, file=sys.stderr)
        notices.append(warn_msg)
    elif mem_avail is None:
        if (is_moe_preset or guard_strict) and not args.force:
            raise CohercerError(
                "Launch guard refused: live MemAvailable is unreadable; cannot verify §7.1 gate "
                "(pass --force to override)."
            )
        limits = guard.forced_limits(
            uma_budget, gtt_need, None, anon_need, hot_cpu_file,
            margin=GUARD_MARGIN_BYTES, gtt_charged=gtt_charged, swap_max=swap_max,
        )
        warn_msg = (
            "warning: live MemAvailable is unreadable; launching with numeric limits derived from the "
            f"UMA budget only (MemoryHigh={limits.memory_high_bytes}, MemoryMax={limits.memory_max_bytes})."
        )
        print(warn_msg, file=sys.stderr)
        notices.append(warn_msg)
    else:
        scope_res = guard.scope_limits(
            uma_budget,
            gtt_need,
            mem_avail,
            anon_need,
            hot_cpu_file,
            margin=GUARD_MARGIN_BYTES,
            gtt_charged=gtt_charged,
            swap_max=swap_max,
        )
        if not scope_res.ok:
            label = preset["name"] if preset else "dense"
            if (is_moe_preset or guard_strict) and not args.force:
                raise CohercerError(
                    f"Launch guard refused ({label}): " + _explain_refusal(scope_res, label)
                )
            # --force (or a non-strict dense launch) overrides the refusal but
            # never drops the cgroup limits: they stay numeric, derived from
            # live MemAvailable, and the miss is announced loudly.
            limits = guard.forced_limits(
                uma_budget, gtt_need, mem_avail, anon_need, hot_cpu_file,
                margin=GUARD_MARGIN_BYTES, gtt_charged=gtt_charged, swap_max=swap_max,
            )
            warn_msg = (
                f"warning: launch guard gate missed ({label}, short by "
                f"{_fmt_gib(limits.forced_shortfall_bytes)}); launching anyway with numeric limits "
                f"MemoryHigh={limits.memory_high_bytes} MemoryMax={limits.memory_max_bytes} "
                f"derived from MemAvailable {_fmt_gib(mem_avail)}. {scope_res.reason}"
            )
            print(warn_msg, file=sys.stderr)
            notices.append(warn_msg)
        else:
            limits = scope_res

    guarded = guard.build_guarded_command(
        plan["argv"],
        limits,
        use_systemd=probe_systemd_run(),
    )
    argv_list = list(guarded.argv)
    if getattr(args, "warm_experts", False):
        # Warm exactly what llama-server will keep on the CPU: the final argv passthrough
        # and LLAMA_ARG_* env override the cohercer-emitted (possibly preflight-picked) N,
        # and an explicit --cpu-moe-layers set is warmed as that set, never as first-N.
        warm_layers_spec = _cpu_moe_layers_from_args(args, preset)
        if moe_report is not None and moe_report.get("cpu_moe_layers"):
            warm_layers_spec = format_layer_ranges(moe_report["cpu_moe_layers"])
        # ``mtp_layer`` is set only when --mtp/preset mtp_experts_cpu emitted the
        # MTP -ot, so warming it follows the actual CPU placement. It is warmed
        # in addition to an explicit layer set (both -ot regexes are live).
        health_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        health_url = f"http://{health_host}:{int(args.port)}/health"
        if warm_layers_spec:
            warm_cmd = warm_experts_command(
                model_path,
                layer_spec=warm_layers_spec,
                mtp_layer=mtp_layer,
                health_url=health_url,
            )
        else:
            warm_setting = effective_n_cpu_moe(
                extra_args=args.extra_arg,
                env=os.environ,
                cli_value=n_cpu_moe,
            )
            if warm_setting == CPU_MOE_ALL:
                warm_n = _warm_moe_block_count(model_path, moe_report)
            else:
                warm_n = int(warm_setting or 0)
            warm_cmd = warm_experts_command(
                model_path, n_cpu_moe=warm_n, mtp_layer=mtp_layer, health_url=health_url
            )
        if warm_cmd:
            quoted_warm = " ".join(shlex.quote(part) for part in warm_cmd)
            for idx in range(len(argv_list) - 2):
                if argv_list[idx] == "sh" and argv_list[idx + 1] == "-c":
                    script = argv_list[idx + 2]
                    if "&& exec \"$@\"" in script:
                        prefix = script.split("&& exec \"$@\"", 1)[0].rstrip()
                        argv_list[idx + 2] = f'{prefix} && {{ {quoted_warm} & exec "$@"; }}'
                    break
    plan["argv"] = argv_list
    if not guarded.systemd_used and guarded.fallback_reason:
        notices.append(guarded.fallback_reason)

    # Hold a blocking sleep/idle/lid-switch inhibitor for the whole run. The
    # 2026-12-12 27b freeze followed a suspend-then-hibernate resume by 38 s, and
    # this wrapper stays outside systemd-run so the lock covers the whole scope.
    no_inhibit = bool(getattr(args, "no_inhibit", False))
    inhibit_available = probe_systemd_inhibit()
    inhibit = inhibit_available and not no_inhibit
    if inhibit:
        plan["argv"] = build_inhibit_argv(
            plan["argv"], f"llama-server {preset['name'] if preset else alias}"
        )
    elif not no_inhibit:
        notices.append(
            "systemd-inhibit is unavailable: launching without a blocking "
            "sleep/idle/lid-switch inhibitor"
        )
    plan["inhibit"] = inhibit

    if args.dry_run:
        if moe_report is not None:
            # The MoE report sized the checkpoints from the same header it read;
            # prefer its numbers so the plan matches the row it reported.
            checkpoint_each_bytes = int(
                moe_report.get("ctx_checkpoint_each_bytes", checkpoint_each_bytes)
            )
            ctx_checkpoint_bytes = int(moe_report.get("ctx_checkpoint_bytes", ctx_checkpoint_bytes))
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
            "no_host": bool(no_host),
            "vulkan_host": bool(dense_vulkan_host),
            "inhibit": bool(inhibit),
            "env": plan["env"],
            "argv": plan["argv"],
            "cache_ram_mib": cache_ram_plan.mib,
            "cache_ram_bytes": cache_ram_bytes,
            "cache_ram_source": cache_ram_plan.source,
            "ctx_checkpoints": ctx_checkpoints,
            "ctx_checkpoint_each_bytes": checkpoint_each_bytes,
            "ctx_checkpoint_bytes": ctx_checkpoint_bytes,
            "slot": {
                "dir": str(slot_dir) if slot_dir is not None else None,
                "quota_mib": int(getattr(args, "slot_quota_mib", SLOT_QUOTA_MIB_DEFAULT)),
                "ctx_checkpoints": slot_ctx_checkpoints,
            },
            "mtp": {
                "enabled": mtp_plan.enabled,
                "layer": mtp_layer,
                "spec_type": MTP_SPEC_TYPE if mtp_plan.enabled else None,
                "spec_draft_n_max": mtp_plan.n_max if mtp_plan.enabled else None,
                "spec_types": list(mtp_plan.spec_types),
            },
            "ngram_spec": _ngram_plan_json(ngram_plan, ngram_host_bytes),
            "guard": {
                "systemd_used": guarded.systemd_used,
                "calibrate": guard_calibrate,
                "gtt_charged": limits.gtt_charged,
                "forced": limits.forced,
                "forced_shortfall_bytes": limits.forced_shortfall_bytes,
                "memory_high_unbounded": limits.memory_high_unbounded,
                "gtt_need_bytes": gtt_need,
                "anon_need_bytes": anon_need,
                "hot_cpu_file_bytes": hot_cpu_file,
                "scope_phys_bytes": limits.scope_phys_bytes,
                "memory_high_bytes": limits.memory_high_bytes,
                "memory_max_bytes": limits.memory_max_bytes,
                "memory_swap_max_bytes": limits.memory_swap_max_bytes,
                "oom_policy": limits.oom_policy,
            },
        }
        if preset and preset.get("name") in ("inkling", "qwen4-35b"):
            summary["xdna"] = load_xdna
            summary["tuning"] = {
                "threads": tuning["threads"],
                "threads_batch": tuning["threads_batch"],
                "cpu_affinity": tuning["cpu_affinity"] or None,
                "ubatch": ubatch,
                "batch": batch,
                "flash_attn": tuning["flash_attn"],
            }
        if notices:
            summary["notices"] = notices
        if moe_report is not None:
            summary["moe_preflight"] = moe_report
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print("cohercer serve --dry-run (no process started, state_dir untouched):")
            if not load_xdna:
                print("  ggml-xdna=disabled (no GGML_BACKEND_PATH/GGML_XDNA_* env; llama-server runs stock)")
            for k, v in plan["env"].items():
                print(f"  {k}={v}")
            for notice in notices:
                print(f"  note: {notice}")
            print(
                f"  sleep-inhibit: {'systemd-inhibit (sleep/idle/lid-switch blocked)' if inhibit else 'off'}"
            )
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

    for notice in notices:
        print(f"note: {notice}", file=sys.stderr)
    child_env = dict(os.environ)
    child_env.update(plan["env"])
    if not load_xdna:
        for key in XDNA_ENV_KEYS:
            child_env.pop(key, None)

    if slot_dir is not None:
        real_slot = Path(os.path.realpath(slot_dir))
        try:
            slot_stat = os.lstat(real_slot)
        except OSError as exc:
            raise CohercerError(f"slot directory {slot_dir} is inaccessible before launch: {exc}") from exc
        if real_slot != slot_dir or not stat.S_ISDIR(slot_stat.st_mode):
            raise CohercerError(f"slot directory {slot_dir} changed before launch; aborting")
        if _slot_path_under_adata(real_slot):
            raise CohercerError(
                f"refusing slot directory {slot_dir}: resolved path {real_slot} is under {ADATA_MOUNT_PREFIX}"
            )
        _validate_slot_fstype(slot_fstype(real_slot), real_slot)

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
            "slot_dir": str(slot_dir) if slot_dir is not None else None,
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

        state_pid = (
            resolve_inhibited_pid(proc.pid, poll=proc.poll)
            if plan.get("inhibit")
            else proc.pid
        )
        _write_state(state_pid)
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
                os.kill(state_pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    os.kill(state_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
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
                "pid": state_pid,
                "webui_url": base_url,
                "api_url": f"{base_url}/v1",
                "log_file": str(log_file),
                "stats_out": str(stats_file),
            }, indent=2))
        else:
            print(f"Server ready (PID {state_pid})")
            print(f"  Web UI     : {base_url}")
            print(f"  OpenAI API : {base_url}/v1")
            print(f"  Log file   : {log_file}")
            print("  Commands   : ./cohercer chat  |  ./cohercer status  |  ./cohercer stop")
        return 0

    # Foreground mode
    proc = subprocess.Popen(plan["argv"], env=child_env)
    state_pid = (
        resolve_inhibited_pid(proc.pid, poll=proc.poll)
        if plan.get("inhibit")
        else proc.pid
    )
    _write_state(state_pid)

    def _forward_sig(signum: int, _frame: Any) -> None:
        try:
            os.kill(state_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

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


def _find_scope_warm_ranges_pids(
    server_pid: int,
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> list[int]:
    """Return PIDs in ``server_pid``'s cgroup whose cmdline contains ``warm_ranges.py``."""
    try:
        cg_lines = (proc_root / str(server_pid) / "cgroup").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    rel_path: str | None = None
    for line in cg_lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel_path = parts[2].strip()
            break
    if not rel_path or rel_path == "/":
        return []

    cgroup_dir = cgroup_root / rel_path.lstrip("/")
    try:
        proc_lines = (cgroup_dir / "cgroup.procs").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []

    matches: list[int] = []
    self_pid = os.getpid()
    for raw in proc_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            cand = int(raw)
        except ValueError:
            continue
        if cand in (server_pid, self_pid):
            continue
        try:
            cmdline = (proc_root / str(cand) / "cmdline").read_bytes()
        except OSError:
            continue
        if b"warm_ranges.py" in cmdline:
            matches.append(cand)
    return matches


def _terminate_scope_warm_ranges(
    server_pid: int,
    *,
    proc_root: Path = Path("/proc"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> list[int]:
    """SIGTERM any ``warm_ranges.py`` helper in ``server_pid``'s scope cgroup."""
    killed: list[int] = []
    for helper_pid in _find_scope_warm_ranges_pids(
        server_pid, proc_root=proc_root, cgroup_root=cgroup_root
    ):
        try:
            os.kill(helper_pid, signal.SIGTERM)
            killed.append(helper_pid)
        except (ProcessLookupError, PermissionError):
            pass
    return killed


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

    helper_pids = _find_scope_warm_ranges_pids(pid)
    print(f"Stopping llama-server (PID {pid}) with SIGTERM...")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    for helper_pid in helper_pids:
        try:
            os.kill(helper_pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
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
# Subcommand: slot (WP-O5 KV slot save/restore)
# ---------------------------------------------------------------------------
def _resolve_server_endpoint(host_arg: str | None, port_arg: int | None) -> tuple[str, int]:
    """Host/port resolution shared with ``status``: CLI, then tracked state, then defaults."""
    _pid, meta = _read_server_state(get_state_dir())
    host = host_arg or (meta.get("host") if meta else None) or "127.0.0.1"
    port = port_arg or (meta.get("port") if meta else None) or 8080
    return str(host), int(port)


def cmd_slot(args: argparse.Namespace) -> int:
    action = args.slot_action
    host, port = _resolve_server_endpoint(args.host, args.port)
    url, payload = build_slot_request(action, args.name, host=host, port=port)
    _pid, meta = _read_server_state(get_state_dir())
    tracked_slot_dir = meta.get("slot_dir") if isinstance(meta, dict) else None
    lock_ctx: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if tracked_slot_dir:
        slot_path = Path(os.path.realpath(tracked_slot_dir))
        try:
            if stat.S_ISDIR(os.lstat(slot_path).st_mode):
                lock_ctx = _slot_dir_lock(slot_path)
        except OSError:
            pass
    with lock_ctx:
        code, body = _http_post_json(url, payload, timeout=float(args.timeout))
    if code is None:
        raise CohercerError(
            f"cannot reach llama-server at http://{host}:{port} (start it with ./cohercer serve)"
        )
    if code != 200:
        detail = body if isinstance(body, str) else json.dumps(body)
        raise CohercerError(f"slot {action} failed (HTTP {code}): {detail}")
    result = {
        "schema": "cohercer/slot/v1",
        "action": action,
        "name": payload["filename"],
        "url": url,
        "http": code,
        "response": body,
    }
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"slot {action} ok (HTTP {code}): {payload['filename']} -> {url}")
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
    print(f"  Models   : cohercer/qwen3.8-27b (ctx={args.ctx}), cohercer/qwen3.5-9b (ctx={args.ctx_9b}), cohercer/inkling-2-mini")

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
def _parse_byte_count(raw: str) -> int:
    try:
        val = int(raw.strip(), 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer byte count, got {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"byte count must be non-negative, got {val}")
    return val


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cohercer",
        description="Portable CLI launcher for NPU_GPU_cohercer (AMD XDNA 2 NPU + Vulkan iGPU).",
        epilog=MODEL_MODE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {COHERCER_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check kernel, /dev/accel/accel0, xrt-smi, GTT/UMA, binaries, and profiles.")
    p_doc.add_argument("--json", action="store_true", help="Emit JSON report.")
    p_doc.add_argument(
        "--no-xdna", action="store_true",
        help="Report the ggml-xdna backend as disabled (serve will not load it).",
    )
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
    p_ctx.add_argument("--model", required=True, help="GGUF file path or preset alias (27b, 9b, 9b-npu).")
    p_ctx.add_argument("--ngl", type=int, default=None, help="GPU offload layers (defaults to preset or block_count).")
    p_ctx.add_argument("--kv-type", choices=("q8_0", "f16", "q4_0", "all"), default="all", help="KV cache quantization type.")
    p_ctx.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_ctx.set_defaults(func=cmd_ctx_budget)

    p_pre = sub.add_parser("preflight", help="Header-only MoE memory estimate and --n-cpu-moe selection (launches nothing).")
    p_pre.add_argument("--model", help="GGUF file path or preset alias (e.g. inkling).")
    p_pre.add_argument("--preset", choices=tuple(PRESETS), help="Built-in model preset (when --model is omitted).")
    p_pre.add_argument("--ctx", type=int, help="Context size (default: preset ctx, else 16384).")
    p_pre.add_argument("--kv-type", choices=("q8_0", "f16", "q4_0"), help="KV cache data type (default: preset, else q8_0).")
    p_pre.add_argument("--parallel", type=int, default=1, help="Number of decoding slots (default: 1).")
    p_pre.add_argument(
        "--ubatch", type=int, default=None,
        help="Physical micro-batch size used to size sliding-window KV and the compute margin (default: preset, else 512).",
    )
    p_pre.add_argument(
        "--batch", type=int, default=None,
        help="Logical batch size used to size the GTT compute margin (default: preset, else 2048).",
    )
    p_pre.add_argument("--n-cpu-moe", type=int, default=None, help="Check this N instead of selecting one.")
    p_pre.add_argument(
        "--cpu-moe-layers", default=None, metavar="SPEC",
        help='Check an explicit expert-layer set instead of N (e.g. "10-21" or "3,5,10-12"); '
        "models the serve -ot placement.",
    )
    p_pre.add_argument(
        "--mtp", action="store_true", default=False,
        help="Model MTP/NextN drafting with the MTP block's experts on the CPU "
        "(preset mtp_experts_cpu=true, or this flag).",
    )
    p_pre.add_argument(
        "--spec-draft-n-max", type=int, default=None, metavar="K",
        help="Draft tokens per speculative pass when MTP is on (llama.cpp default: 3).",
    )
    p_pre.add_argument(
        "--ngram-spec", action=argparse.BooleanOptionalAction, default=None,
        help="Model n-gram speculation (ngram-mod table + rollback checkpoint) in the RAM need "
        "(default: preset ngram_spec, off for every shipped preset; mutually exclusive with --mtp).",
    )
    p_pre.add_argument("--ngl", type=int, help="GPU offload layers (default: preset, else all).")
    p_pre.add_argument("--no-host", action="store_true", help="Model llama-server --no-host (no Vulkan_Host buffer).")
    p_pre.add_argument("--llama-dir", help="llama.cpp tree to probe for Vulkan NVFP4+scale support.")
    p_pre.add_argument(
        "--no-xdna", action="store_true",
        help="Model a run without ggml-xdna (llama-bench or plain llama-server); default models './cohercer serve'.",
    )
    p_pre.add_argument(
        "--assume-vulkan-nvfp4-scale", action="store_true",
        help="Place NVFP4+scale weights as a patched Vulkan build would (skips the source probe).",
    )
    p_pre.add_argument(
        "--moe-cache-mib", type=int, default=None,
        help="Upstream --moe-cache-mib to model (default: preset, else 0).",
    )
    p_pre.add_argument(
        "--moe-cache-cpu-share", type=float, default=None,
        help="Upstream --moe-cache-cpu-share 0..1 to model (default: preset, else llama.cpp 0.0).",
    )
    p_pre.add_argument(
        "--cache-ram", type=int, default=None, metavar="MIB",
        help="Model llama-server's host prompt cache (--cache-ram; default: preset cache_ram_mib, "
        "else 1024 MiB). A passthrough -cram/--cache-ram or LLAMA_ARG_CACHE_RAM is honoured.",
    )
    p_pre.add_argument(
        "--pair-search", action="store_true",
        help="List the feasible K-C1 (N, --moe-cache-mib) pairs at the GTT stop line.",
    )
    p_pre.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_pre.set_defaults(func=cmd_preflight)

    p_srv = sub.add_parser(
        "serve",
        help="Launch unmodified llama-server with Vulkan0 + XDNA0 Mode 2a NPU offload.",
        epilog=MODEL_MODE_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_srv.add_argument(
        "--preset",
        choices=("auto", *PRESETS),
        help="Built-in model preset (auto, 27b, 9b, 9b-npu, inkling, qwen4-35b; default: auto when --model is omitted).",
    )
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
    p_srv.add_argument(
        "--ubatch", type=int, default=None,
        help="Physical micro-batch size (default: inkling preset, else 512).",
    )
    p_srv.add_argument(
        "--batch", type=int, default=None,
        help="Logical batch size (default: inkling preset, else 2048).",
    )
    p_srv.add_argument("--parallel", type=int, default=1, help="Number of decoding slots (default: 1).")
    p_srv.add_argument(
        "--threads", type=int, default=None,
        help="Inkling only: CPU generation threads (llama-server -t; drops auto affinity).",
    )
    p_srv.add_argument(
        "--threads-batch", type=int, default=None,
        help="Inkling only: CPU batch/prompt threads (llama-server -tb).",
    )
    p_srv.add_argument(
        "--cpu-mask", default=None,
        help="Inkling only: CPU affinity hex mask, lowercase 0x (llama-server -C; drops auto pair and sizes -t to popcount unless --threads is set).",
    )
    p_srv.add_argument(
        "--cpu-range", default=None,
        help="Inkling only: CPU affinity range lo-hi with lo <= hi < 512 (llama-server -Cr; drops auto pair and sizes -t to count unless --threads is set).",
    )
    p_srv.add_argument(
        "--cpu-strict", type=int, choices=(0, 1), default=None,
        help="Inkling only: strict CPU placement (llama-server --cpu-strict; drops auto pair).",
    )
    p_srv.add_argument(
        "--cpu-mask-batch", default=None,
        help="Inkling only: batch CPU affinity hex mask, lowercase 0x (llama-server -Cb; drops auto pair and sizes -tb to popcount unless --threads-batch is set).",
    )
    p_srv.add_argument(
        "--cpu-range-batch", default=None,
        help="Inkling only: batch CPU affinity range lo-hi with lo <= hi < 512 (llama-server -Crb; drops auto pair and sizes -tb to count unless --threads-batch is set).",
    )
    p_srv.add_argument(
        "--cpu-strict-batch", type=int, choices=(0, 1), default=None,
        help="Inkling only: strict batch CPU placement (llama-server --cpu-strict-batch; drops auto pair).",
    )
    p_srv.add_argument(
        "--flash-attn", choices=("on", "off", "auto"), default=None,
        help="Inkling only: flash attention mode (default: inkling preset, else on).",
    )
    p_srv_xdna = p_srv.add_mutually_exclusive_group()
    p_srv_xdna.add_argument(
        "--xdna", action="store_true", default=None,
        help="MoE presets (inkling, qwen4-35b) only: force loading ggml-xdna even when the preset disables it.",
    )
    p_srv_xdna.add_argument(
        "--no-xdna", action="store_true", default=False,
        help="Do not set GGML_BACKEND_PATH/GGML_XDNA_* (stock llama-server); allowed for presets that load "
        "ggml-xdna (27b, 9b-npu, inkling). -ngl stays the same, so layers off Vulkan run on CPU.",
    )
    p_srv.add_argument(
        "--allow-vulkan-host", action="store_true", default=False,
        help="Dense presets without ggml-xdna: do not append llama-server --no-host; keep CPU-resident "
        "layers in the pinned Vulkan_Host GTT buffer (the preflight then counts them in GTT need).",
    )
    p_srv.add_argument("--no-webui", action="store_true", help="Disable llama-server Web UI.")
    p_srv.add_argument("--daemon", action="store_true", help="Run in background and wait for /health readiness.")
    p_srv.add_argument(
        "--no-inhibit", action="store_true", default=False,
        help="Do not wrap llama-server in systemd-inhibit (skip the blocking sleep/idle/lid-switch lock).",
    )
    p_srv.add_argument("--startup-timeout", type=int, default=180, help="Daemon health wait timeout in seconds.")
    p_srv.add_argument(
        "--n-cpu-moe",
        type=int,
        default=None,
        help="Keep MoE expert weights of the first N layers on CPU (default for MoE models: smallest N that fits).",
    )
    p_srv.add_argument(
        "--cpu-moe-layers",
        default=None,
        metavar="SPEC",
        help='Keep an explicit expert-layer set on CPU via -ot (e.g. "10-21" or "3,5,10-12"); '
        "mutually exclusive with --n-cpu-moe/-ncmoe.",
    )
    p_srv.add_argument(
        "--mtp", action="store_true", default=False,
        help="Enable MTP/NextN speculative decoding with the draft block's experts on the CPU: "
        "emits llama-server --spec-type draft-mtp, --spec-draft-n-max K and "
        "-ot 'blk.N.ffn_.*_exps=CPU' for the model's MTP layer (default: preset mtp_experts_cpu, off).",
    )
    p_srv.add_argument(
        "--spec-draft-n-max", type=int, default=None, metavar="K",
        help="Tokens to draft per MTP pass (llama-server --spec-draft-n-max; default: 3, llama.cpp's own).",
    )
    p_srv.add_argument(
        "--ngram-spec", action=argparse.BooleanOptionalAction, default=None,
        help="n-gram speculative decoding: emits llama-server --spec-type ngram-mod "
        "--spec-ngram-mod-n-match 24 --spec-ngram-mod-n-min 48 --spec-ngram-mod-n-max 64 "
        "(run 20: 1.21x aggregate decode on a real agent trace). Default: preset ngram_spec "
        "(off everywhere: row 24 quality check found 6 vs 1 clear non-argmax tokens vs baseline, "
        "so this is opt-in). Mutually exclusive with --mtp; your own --spec-* "
        "passthrough wins and cohercer adds no duplicate flag.",
    )
    p_srv.add_argument(
        "--moe-cache-mib", type=int, default=None,
        help="Vulkan0 cache of hot host-resident MoE experts in MiB (llama.cpp --moe-cache-mib; default: preset, else off).",
    )
    p_srv.add_argument(
        "--moe-cache-cpu-share", type=float, default=None,
        help="Share of moe-cache misses the CPU computes, 0..1 (llama.cpp --moe-cache-cpu-share; default: preset, else 0.0).",
    )
    p_srv.add_argument(
        "--cache-ram", type=int, default=None, metavar="MIB",
        help="llama-server host prompt cache size in MiB (llama.cpp --cache-ram; default: preset "
        "cache_ram_mib, else 1024 MiB; upstream defaults to 8192 MiB). 0 disables it. Not emitted "
        "when the tree lacks the flag or the user already passes -cram/--cache-ram or "
        "LLAMA_ARG_CACHE_RAM.",
    )
    p_srv.add_argument(
        "--slot-dir",
        nargs="?",
        const="",
        default=None,
        metavar="PATH",
        help="Enable KV slot persistence in PATH (llama-server --slot-save-path; "
        "default: ~/.cache/cohercer/slots/ when given without a value). Off unless set.",
    )
    p_srv.add_argument(
        "--slot-quota-mib",
        type=int,
        default=SLOT_QUOTA_MIB_DEFAULT,
        metavar="MIB",
        help=f"Prune cohercer-*.bin slot files to this total before launch (default: {SLOT_QUOTA_MIB_DEFAULT}).",
    )
    p_srv.add_argument("--force", action="store_true", default=False, help="Override live MemAvailable and GTT OOM preflight checks.")
    p_srv.add_argument(
        "--strict-preflight", action="store_true",
        help="MoE models: refuse to launch when the memory estimate does not fit (default: warn and launch).",
    )
    p_srv.add_argument(
        "--assume-vulkan-nvfp4-scale", action="store_true",
        help="MoE preflight: treat the llama.cpp build as able to run NVFP4+scale weights on Vulkan.",
    )
    p_srv.add_argument(
        "--guard-calibrate", action="store_true", default=False,
        help="Launch guard: use calibration scope limits (MemoryHigh=infinity, MemoryMax=uma_budget).",
    )
    p_srv.add_argument(
        "--guard-swap", type=_parse_byte_count, default=None, metavar="BYTES",
        help="Launch guard: override MemorySwapMax in bytes (default: 2 GiB).",
    )
    p_srv.add_argument(
        "--guard-strict", action="store_true", default=False,
        help="Launch guard: turn dense mode §7.1 gate misses into refusals (unless --force).",
    )
    p_srv.add_argument(
        "--warm-experts", action="store_true", default=False,
        help="Warm CPU MoE expert byte ranges into page cache inside the server scope after /health.",
    )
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
        choices=(
            "qwen3.8-27b", "qwen3.5-9b", "inkling-2-mini",
            "cohercer/qwen3.8-27b", "cohercer/qwen3.5-9b", "cohercer/inkling-2-mini",
        ),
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

    p_slot = sub.add_parser(
        "slot",
        help="Save or restore a llama-server KV slot (WP-O5; requires serve --slot-dir).",
    )
    slot_sub = p_slot.add_subparsers(dest="slot_action", required=True)
    for action in ("save", "restore"):
        p_action = slot_sub.add_parser(
            action,
            help=f"POST /slots/0?action={action} with cohercer-<name>.bin.",
        )
        p_action.add_argument(
            "name", help="Slot name: 1-64 characters from [A-Za-z0-9_-] (stored as cohercer-<name>.bin)."
        )
        p_action.add_argument("--host", default=None, help="Server host (default: tracked state or 127.0.0.1).")
        p_action.add_argument("--port", type=int, default=None, help="Server port (default: tracked state or 8080).")
        p_action.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout in seconds (default: 60).")
        p_action.add_argument("--json", action="store_true", help="Emit JSON output.")
        p_action.set_defaults(func=cmd_slot)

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
