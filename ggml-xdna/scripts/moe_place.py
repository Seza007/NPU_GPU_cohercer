"""llama.cpp v2 weight placement model for MoE GGUF headers.

This is the WP-Q1 replacement for the coarse ``cohercer.place_moe_tensors``
bucket model.  It splits the host side into every pool the launch gate needs:
file-backed mmap pages, anonymous RAM, CPU_REPACK scratch, pinned XDNA host
memory, Vulkan host fallback and lazily mapped arch tensors.

The rules mirror llama.cpp at the pinned ``llama.cpp-inkling`` tree:

* Input layers are always on the CPU and use ``GET_ROWS``
  (``src/llama-model.cpp:1935-1937``; ``src/llama-arch.cpp:1227``), so they are
  never repacked and never Vulkan device weights.
* ``per_layer_token_embd`` on ``qwen4exp`` is created with
  ``TENSOR_READ_LAZY`` (``src/models/qwen4exp.cpp:216-217``).  Lazy tensors are
  gathered on the host, are meaningful only with mmap, and skip tensors of at
  most 4 GiB in ``auto`` mode (``src/llama-model-loader.cpp:1185-1210``).
* CPU matmul and ``MUL_MAT_ID`` weights of the repackable types become anon
  repack buffers: AVX2 covers q4_0, q4_k, iq4_nl and mxfp4, AVX-512 adds q2_k
  (``ggml/src/ggml-cpu/repack.cpp:4979-5118,5231``).  q5_k, q6_k, q8_0 and
  q1_0 are NEON-only on this tree.
* Qwen4 stores one MTP block as ``blk.{n_layer}`` where
  ``n_layer = block_count - nextn_predict_layers``
  (``src/llama-hparams.cpp:362-363``; ``src/llama-model.cpp:4219-4221``).
  It is skipped unless MTP loading is on.

The module is stdlib-only and safe to import under ``python3 -I``.  It performs
no I/O at import time; ``/proc/cpuinfo`` is read only when
``host_repack_types()`` is called without an injected ``cpuinfo_text``.
"""

from __future__ import annotations

import platform
import re
from typing import Any, Iterable

__all__ = [
    "ARM_NEON_REPACK_TYPES",
    "GET_ROWS_PREFIXES",
    "INPUT_LAYER_PREFIXES",
    "LAZY_ARCH_TENSOR_PREFIXES",
    "X86_AVX512_REPACK_TYPES",
    "X86_BASE_REPACK_TYPES",
    "XDNA_WEIGHT_TYPES",
    "host_repack_types",
    "is_blk_mtp_tensor",
    "place_tensors",
]

GIB = 1024 ** 3

# CPU repack coverage, split by host ISA (WP-Q1 / F3 / B4).
# ggml/src/ggml-cpu/repack.cpp: q4_0 avx2 (:4980), q4_k avx2 (:5021),
# q2_k avx512 (:5048), iq4_nl avx2 (:5087), mxfp4 avx2 (:5109).
X86_BASE_REPACK_TYPES = frozenset({"q4_0", "q4_k", "iq4_nl", "mxfp4"})
X86_AVX512_REPACK_TYPES = frozenset({"q2_k"})
# NEON/aarch64-only layouts: q5_k, q6_k, q8_0 and q1_0 are not repacked on x86.
ARM_NEON_REPACK_TYPES = frozenset(
    {"q4_0", "q4_k", "q2_k", "q5_k", "q6_k", "iq4_nl", "mxfp4", "q8_0", "q1_0"}
)

# llama.cpp LAYER_INPUT tensors are token embeddings (GGML_OP_GET_ROWS).  The
# extra spellings cover older/non-llama.cpp converted GGUFs ("embd",
# "model.tok_embd").
INPUT_LAYER_PREFIXES: tuple[str, ...] = (
    "token_embd",
    "per_layer_token_embd",
    "tok_embd_per_layer",
)
GET_ROWS_PREFIXES: tuple[str, ...] = INPUT_LAYER_PREFIXES
_INPUT_LAYER_COMPONENTS = frozenset(
    {"token_embd", "per_layer_token_embd", "tok_embd_per_layer", "tok_embd", "embd"}
)

# Arch-marked lazy tensors (TENSOR_READ_LAZY in src/models/*.cpp).
LAZY_ARCH_TENSOR_PREFIXES: dict[str, tuple[str, ...]] = {
    "qwen4exp": ("per_layer_token_embd",),
}

# Same pattern llama.cpp uses for --n-cpu-moe (LLM_FFN_EXPS_REGEX).
_MOE_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_(?:up|down|gate|gate_up)_(?:ch|)exps")
_BLK_TENSOR_RE = re.compile(r"^blk\.(\d+)\.")

# Matmul weights ggml-xdna claims in accel mode (cohercer.XDNA_WEIGHT_TYPES /
# src/ggml-xdna.cpp is_npu_supported_weight_dtype).
XDNA_WEIGHT_TYPES = frozenset({"bf16", "f16", "q4_0", "q4_k", "q5_k", "q6_k"})

# llama.cpp lazy_read::add(): auto mode ignores tensors of 4 GiB or less.
AUTO_LAZY_MIN_BYTES = 4 * GIB

_CPUINFO_PATH = "/proc/cpuinfo"


def _normalize_machine(machine: str) -> str:
    value = machine.strip().lower()
    if value in {"x86_64", "amd64", "x64"}:
        return "x86_64"
    if value in {"aarch64", "arm64"}:
        return "aarch64"
    return value


def _read_cpuinfo() -> str:
    """Read ``/proc/cpuinfo`` lazily.

    Kept as a plain ``open`` call so tests can patch ``builtins.open`` without
    touching the filesystem.  A missing or unreadable file means "no flags".
    """
    try:
        with open(_CPUINFO_PATH, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError:
        return ""


def _cpuinfo_flags(cpuinfo_text: str) -> frozenset[str]:
    """Return the union of ``flags``/``Features`` tokens in cpuinfo text."""
    flags: set[str] = set()
    for line in cpuinfo_text.splitlines():
        key, sep, value = line.partition(":")
        if not sep:
            continue
        if key.strip().lower() in {"flags", "features"}:
            flags.update(value.split())
    return frozenset(flags)


def host_repack_types(
    *,
    cpuinfo_text: str | None = None,
    machine: str | None = None,
) -> frozenset[str]:
    """CPU matmul weight types llama.cpp repacks on this host.

    ``machine`` and ``cpuinfo_text`` are injectable so tests are deterministic
    and so importing this module never touches the filesystem.
    """
    if machine is None:
        machine = platform.machine()
    normalized = _normalize_machine(machine)

    if normalized == "x86_64":
        if cpuinfo_text is None:
            cpuinfo_text = _read_cpuinfo()
        types = set(X86_BASE_REPACK_TYPES)
        if "avx512f" in _cpuinfo_flags(cpuinfo_text):
            types |= X86_AVX512_REPACK_TYPES
        return frozenset(types)

    if normalized == "aarch64":
        return ARM_NEON_REPACK_TYPES

    return frozenset()


def is_blk_mtp_tensor(name: str, n_main_blocks: int) -> bool:
    """True when ``name`` belongs to a block at or past the MTP block index.

    Qwen4 stores ``nextn_predict_layers`` MTP blocks after the main trunk, so
    ``blk.{n_layer}`` is the first MTP block (``llama-hparams.cpp:362-363``).
    """
    match = _BLK_TENSOR_RE.match(name)
    if match is None:
        return False
    return int(match.group(1)) >= n_main_blocks


def _has_named_prefix(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def _is_input_layer(name: str) -> bool:
    """True for llama.cpp ``LAYER_INPUT`` / ``GET_ROWS`` embedding tensors."""
    if _has_named_prefix(name, "embd"):
        return True
    for prefix in INPUT_LAYER_PREFIXES:
        if _has_named_prefix(name, prefix):
            return True
    # "model.tok_embd.weight" and similar nested spellings.
    return any(part in _INPUT_LAYER_COMPONENTS for part in name.split(".")[1:])


def _meta_int(meta: dict[str, Any], key: str, default: int) -> int:
    value = meta.get(key, default)
    if isinstance(value, list):
        return max((int(item) for item in value), default=default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _layer_counts(
    tensors: Iterable[dict[str, Any]], meta: dict[str, Any]
) -> tuple[int, int]:
    """Return ``(n_layer, n_layer_all)`` for the trunk and any MTP blocks."""
    arch = str(meta.get("general.architecture", "llama"))
    block_count = meta.get(f"{arch}.block_count")
    if block_count is None:
        max_block = -1
        for tensor in tensors:
            match = _BLK_TENSOR_RE.match(str(tensor.get("name", "")))
            if match is not None:
                max_block = max(max_block, int(match.group(1)))
        n_layer_all = max_block + 1
    else:
        n_layer_all = _meta_int(meta, f"{arch}.block_count", 0)

    nextn = _meta_int(meta, f"{arch}.nextn_predict_layers", 0)
    nextn = max(0, min(nextn, n_layer_all))
    return n_layer_all - nextn, n_layer_all


def _i_gpu_start(n_slots: int, ngl: int | None) -> int:
    """First cache slot on the GPU (llama.cpp ``max(n_layer_all + 1 - ngl, 0)``)."""
    if ngl is None or ngl < 0:
        return 0
    return max(n_slots + 1 - ngl, 0)


def _lazy_eligible(
    arch: str, name: str, lazy_mode: str, nbytes: int, mmap: bool
) -> bool:
    if not mmap:
        return False
    if lazy_mode == "auto":
        if nbytes <= AUTO_LAZY_MIN_BYTES:
            return False
    elif lazy_mode != "on":
        return False
    return any(
        _has_named_prefix(name, prefix)
        for prefix in LAZY_ARCH_TENSOR_PREFIXES.get(arch, ())
    )


def place_tensors(
    tensors: Iterable[dict[str, Any]],
    meta: dict[str, Any],
    *,
    n_cpu_moe: int = 0,
    cpu_moe_layers: frozenset[int] | None = None,
    ngl: int = 0,
    mmap: bool = True,
    no_host: bool = False,
    lazy_mode: str = "auto",
    load_mtp: bool = False,
    mtp_experts_cpu: bool = False,
    xdna_types: frozenset[str] = XDNA_WEIGHT_TYPES,
    claim_mul_mat_id: bool = False,
    repack: bool = True,
    repack_types: frozenset[str] | None = None,
    vulkan_nvfp4_scale: bool = False,
) -> dict[str, Any]:
    """Place every tensor of a header-only GGUF into a v2 memory pool.

    Returns byte totals for the eight WP-Q1 pools:

    ``vulkan0``
        Vulkan device weights.
    ``vulkan_host``
        Non-mmap fallback host weights (``Vulkan_Host``) that Vulkan keeps
        pinned for GPU/CPU hybrid use.
    ``xdna_host_pinned``
        Weights claimed by ggml-xdna in pinned RAM (``XDNA_Host``).
    ``cpu_repack_anon``
        Anonymous CPU_REPACK buffers for CPU matmul / ``MUL_MAT_ID`` weights.
    ``cpu_anon``
        Anonymous CPU weights with mmap off (including the non-lazy PLE).
    ``cpu_file``
        Hot file-backed CPU weights under mmap (CPU-moe experts, token_embd).
    ``lazy_file``
        Arch-marked lazy GGUF ranges (Qwen4 ``per_layer_token_embd``).
    ``hot_cpu_file``
        Convenience alias for ``cpu_file`` for the §7.1 launch floor.

    ``skipped_mtp`` is reported separately and never counted in a pool.

    Experts are kept on the CPU-list either by the llama.cpp first-N rule
    (``layer < n_cpu_moe``) or, when ``cpu_moe_layers`` is given, only for the
    layers in that explicit set (the ``-ot 'blk\\.(...)\\.ffn_.*_exps\\.weight=CPU'``
    placement). ``cpu_moe_layers`` takes precedence over ``n_cpu_moe``.
    With MTP loaded, ``mtp_experts_cpu`` additionally keeps the MTP block's
    experts (``layer >= n_layer``) host-resident; the two rules union, and a
    layer matched by both is still counted once.
    """
    if ("metadata" in meta and isinstance(meta.get("metadata"), dict)
            and "general.architecture" not in meta):
        meta = meta["metadata"]

    lazy_key = str(lazy_mode).strip().lower()
    if lazy_key not in {"auto", "on", "off"}:
        raise ValueError(f"lazy_mode must be 'auto', 'on' or 'off', got {lazy_mode!r}")

    if repack_types is None:
        repack_types = host_repack_types()

    tensor_list = list(tensors)
    arch = str(meta.get("general.architecture", "llama"))
    n_layer, n_layer_all = _layer_counts(tensor_list, meta)
    n_slots = n_layer_all if load_mtp else n_layer
    first_gpu = _i_gpu_start(n_slots, ngl)

    xdna = xdna_types or frozenset()

    # A stock Vulkan backend cannot use NVFP4 weights that carry a .scale.
    scaled = {
        str(t["name"])[: -len(".scale")]
        for t in tensor_list
        if str(t.get("name", "")).endswith(".scale")
    }
    unsupported: set[str] = set()
    if not vulkan_nvfp4_scale:
        for tensor in tensor_list:
            name = str(tensor.get("name", ""))
            stem, _, suffix = name.rpartition(".")
            if suffix == "weight" and stem in scaled and tensor.get("type") == "nvfp4":
                unsupported.add(stem)

    pools: dict[str, int] = {
        "vulkan0": 0,
        "vulkan_host": 0,
        "xdna_host_pinned": 0,
        "cpu_repack_anon": 0,
        "cpu_anon": 0,
        "cpu_file": 0,
        "lazy_file": 0,
    }
    skipped_mtp = 0

    for tensor in tensor_list:
        name = str(tensor.get("name", ""))
        nbytes = int(tensor.get("nbytes", 0))
        dtype = str(tensor.get("type", ""))

        block = _BLK_TENSOR_RE.match(name)
        is_expert = bool(_MOE_EXPERT_TENSOR_RE.match(name))
        is_input = _is_input_layer(name)

        if block is not None and int(block.group(1)) >= n_layer:
            if not load_mtp:
                skipped_mtp += nbytes
                continue

        if _lazy_eligible(arch, name, lazy_key, nbytes, mmap):
            pools["lazy_file"] += nbytes
            continue

        # ---- CPU-list selection (cohercer.py:1463-1473) -------------------
        if block is not None:
            layer = int(block.group(1))
            cpu_list = layer < first_gpu
            if is_expert:
                # WP-L4a: an explicit --cpu-moe-layers set replaces the
                # llama.cpp first-N rule; otherwise the first n_cpu_moe
                # layers stay host-resident.
                if cpu_moe_layers is not None:
                    if layer in cpu_moe_layers:
                        cpu_list = True
                elif layer < n_cpu_moe:
                    cpu_list = True
                # WP-L1a: --mtp emits ``-ot 'blk.N.ffn_.*_exps=CPU'`` for the
                # MTP block, so its experts stay host-resident even when N does
                # not reach that layer.  They land in the same pool as an
                # ``--n-cpu-moe 41`` placement, so the bytes are counted once.
                if mtp_experts_cpu and layer >= n_layer:
                    cpu_list = True
        elif is_input:
            cpu_list = True
        else:
            cpu_list = n_slots < first_gpu

        # ---- destination -------------------------------------------------
        repackable = (
            repack
            and not is_input
            and dtype in repack_types
        )
        cpu_only = name.rpartition(".")[0] in unsupported

        if cpu_only:
            # Vulkan cannot use this weight; it must live on the CPU.
            if repackable:
                pools["cpu_repack_anon"] += nbytes
            elif mmap:
                pools["cpu_file"] += nbytes
            else:
                pools["cpu_anon"] += nbytes
            continue

        if (
            cpu_list
            and xdna
            and dtype in xdna
            and name.endswith(".weight")
            and not is_input
            and (not is_expert or claim_mul_mat_id)
        ):
            pools["xdna_host_pinned"] += nbytes
            continue

        if not cpu_list:
            pools["vulkan0"] += nbytes
            continue

        if is_input:
            # LAYER_INPUT is a CPU GET_ROWS tensor: file-backed with mmap and
            # anonymous without it.  Never repacked.
            if mmap:
                pools["cpu_file"] += nbytes
            else:
                pools["cpu_anon"] += nbytes
            continue

        if mmap:
            if repackable:
                pools["cpu_repack_anon"] += nbytes
            else:
                pools["cpu_file"] += nbytes
            continue

        if no_host:
            if repackable:
                pools["cpu_repack_anon"] += nbytes
            else:
                pools["cpu_anon"] += nbytes
            continue

        # No mmap and a host buffer is allowed: llama.cpp chooses Vulkan_Host,
        # which is a pinned host buffer, not a CPU_REPACK buffer.
        pools["vulkan_host"] += nbytes

    pools["hot_cpu_file"] = pools["cpu_file"]
    pools["skipped_mtp"] = skipped_mtp
    return pools
