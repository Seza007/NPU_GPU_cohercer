"""Hybrid attention, indexer, recurrent, and PLE KV/state memory estimator.

Implements WP-Q2 for hybrid linear/full-attention architectures (such as
``qwen4exp`` and ``qwen35moe``) as well as standard dense and SWA models,
mirroring ``~/llama.cpp-inkling/src/`` tensor allocations:

* Trunk layer count excludes NextN/MTP layers:
  ``n_layer = block_count - nextn_predict_layers``
  (``llama-hparams.cpp:362-364``, ``llama-model.cpp:1615-1618``).
  Main-context hybrid and dense filters skip ``il >= n_layer``
  (``llama-model.cpp:3406-3417,3510-3516``).
* Attention KV cache allocates K and V tensors per attention layer
  (``llama-kv-cache.cpp:85,163,209-210,230-235``) over ``n_ctx_seq`` cells
  padded to 256 (``llama-context.cpp:424-440``).
* **R4 Micro-Fix #3 (settled K-only indexer cache):** ``llama_memory_hybrid_idx``
  sets ``n_head_kv = 1``, ``n_embd_head_k_full = indexer_head_size *
  (indexer_kpool > 0 ? indexer_kpool_row : 1)``, and tricks ``llama_kv_cache``
  into MLA mode (``n_embd_head_k_mla_impl = n_embd_head_v_mla_impl =
  indexer_head_size`` at ``llama-memory-hybrid-idx.cpp:62-64``;
  ``llama-hparams.cpp:313-317``).  Because ``is_mla() == true``,
  ``llama-kv-cache.cpp:163,230-235`` sets ``has_v = false`` and ``v = nullptr``
  so **zero** indexer V cache is allocated (``+0 GiB``).
* Recurrent GDN/SSM state (``cache_r_l*``, ``cache_s_l*``, and ``rs_replay``
  pending ``cache_spk_l*``/``cache_spv_l*``/``cache_spgb_l*``) uses F32 tensors
  sized by ``rs_size = max(1, n_seq_max)``, ``n_embd_r()``, ``n_embd_s()``,
  and ``n_rs_seq`` (``llama-model.cpp:3151-3156``,
  ``llama-hparams.cpp:208-273``, ``llama-memory-recurrent.cpp:38,107-137``).
* PLE conv history (``cache_ple_r_l*``) lives in F32 recurrent state for each
  recurrent layer listed in ``ple.layers``, sized by ``ple_conv_state()``
  (``llama-hparams.cpp:283-290``, ``llama-memory-recurrent.cpp:140-148``,
  ``models/qwen4exp.cpp:89-166``).

This module uses only the Python standard library and performs zero I/O at
import time (safe under ``python3 -I``).
"""

from __future__ import annotations

import math
from typing import Any

__all__ = [
    "KV_BPE",
    "RS_REPLAY_ARCHES",
    "estimate",
    "estimate_checkpoint",
    "estimate_mtp",
]

# Bytes per element for supported GGML KV cache types (matches cohercer.KV_BPE).
KV_BPE: dict[str, float] = {
    "f32": 4.0,
    "bf16": 2.0,
    "f16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

_F32_BYTES = 4

# Architectures using rs_replay when n_rs_seq > 0 (llama-context.cpp:194-199).
RS_REPLAY_ARCHES: frozenset[str] = frozenset({
    "qwen35",
    "qwen35moe",
    "qwen4exp",
    "clover_moe",
    "kimi_k3",
    "kimi_k31",
    "glm5_next",
    "bailingmoe3",
    "raon1_mini",
})

# Hybrid architectures whose load_arch_hparams defaults full_attention_interval=4
# when attention.recurrent_layers is absent (e.g. models/qwen4exp.cpp:152-159,
# models/qwen35moe.cpp:20-26).
_DEFAULT_INTERVAL_HYBRID_ARCHES: frozenset[str] = frozenset({
    "qwen4exp",
    "qwen35",
    "qwen35moe",
    "qwen3next",
    "clover_moe",
    "minimax-01",
    "zonos3",
})

# Purely recurrent architectures (llama-arch.cpp:1473-1485).
_RECURRENT_ARCHES: frozenset[str] = frozenset({
    "mamba",
    "mamba2",
    "rwkv6",
    "rwkv6qwen2",
    "rwkv7",
    "arwkv7",
})


def _unwrap_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """Accept either raw GGUF metadata or a header wrapper containing ``metadata``."""
    inner = meta.get("metadata")
    if isinstance(inner, dict):
        return inner
    return meta


def _pad256(value: int) -> int:
    """GGML_PAD(value, 256) cell alignment (llama-context.cpp:424,430)."""
    return (value + 255) // 256 * 256


def _layer_value(meta: dict[str, Any], arch: str, key: str, layer: int, default: int) -> int:
    """Read a scalar or per-layer array GGUF metadata integer."""
    full_key = f"{arch}.{key}"
    val = meta.get(full_key, default)
    if val is None:
        return default
    if isinstance(val, list):
        if layer >= len(val):
            raise ValueError(f"{full_key} has {len(val)} entries, need layer {layer}")
        return int(val[layer])
    return int(val)


def _resolve_recurrent_flags(meta: dict[str, Any], arch: str, n_layer: int) -> list[bool]:
    """Return per-trunk-layer recurrent flags (models/qwen4exp.cpp:152-159)."""
    recr_key = f"{arch}.attention.recurrent_layers"
    if recr_key in meta and meta[recr_key] is not None:
        raw = meta[recr_key]
        if isinstance(raw, list):
            if len(raw) < n_layer:
                raise ValueError(f"{recr_key} has {len(raw)} entries, need at least {n_layer}")
            return [bool(raw[il]) for il in range(n_layer)]
        return [bool(raw)] * n_layer

    interval_key = f"{arch}.full_attention_interval"
    if interval_key in meta and meta[interval_key] is not None:
        interval = int(meta[interval_key])
        if interval <= 0:
            raise ValueError(f"{interval_key} must be positive, got {interval}")
        return [((il + 1) % interval) != 0 for il in range(n_layer)]

    if arch in _DEFAULT_INTERVAL_HYBRID_ARCHES:
        return [((il + 1) % 4) != 0 for il in range(n_layer)]

    if arch in _RECURRENT_ARCHES:
        return [True] * n_layer

    return [False] * n_layer


def _resolve_indexer_head_k(meta: dict[str, Any], arch: str) -> int:
    """Return K-only indexer head dim (llama-memory-hybrid-idx.cpp:52-64)."""
    head_size = int(meta.get(f"{arch}.attention.indexer.key_length", 0) or 0)
    if head_size <= 0:
        return 0

    kpool = int(meta.get(f"{arch}.attention.indexer.kpool", 0) or 0)
    ratios = meta.get(f"{arch}.attention.compress_ratios")
    if kpool == 0 and isinstance(ratios, list):
        for raw_r in ratios:
            r = int(raw_r)
            if r > 0:
                if kpool != 0 and r != kpool:
                    raise ValueError(f"QSA layers must share one compress ratio, got {kpool} and {r}")
                kpool = r
    elif kpool == 0 and ratios is not None:
        kpool = int(ratios)

    if kpool > 0:
        # models/qwen4exp.cpp:81 sets indexer_kpool_row = 2 (raw key | pooled key);
        # llama-hparams.h:357 defaults indexer_kpool_row = 3 (key | gate | pooled).
        kpool_row = 2 if arch == "qwen4exp" else 3
        return head_size * kpool_row
    return head_size


def _compute_recurrent_dims(meta: dict[str, Any], arch: str) -> tuple[int, int, int, int, int, int]:
    """Return (n_embd_r, n_embd_s, ssm_d_conv, n_k, n_v, n_gb) for SSM/GDN layers.

    Mirrors ``llama_hparams::n_embd_r()`` (``llama-hparams.cpp:208-244``),
    ``llama_hparams::n_embd_s()`` (``llama-hparams.cpp:246-273``), and
    ``llama_memory_recurrent`` pending GDN sizes
    (``llama-memory-recurrent.cpp:124-127``).
    """
    ssm_d_conv = int(meta.get(f"{arch}.ssm.conv_kernel", 0) or 0)
    ssm_d_inner = int(meta.get(f"{arch}.ssm.inner_size", 0) or 0)
    ssm_d_state = int(meta.get(f"{arch}.ssm.state_size", 0) or 0)
    ssm_n_group = int(meta.get(f"{arch}.ssm.group_count", 0) or 0)
    ssm_dt_rank = int(meta.get(f"{arch}.ssm.time_step_rank", 0) or 0)

    # llama-hparams.cpp:239,272
    n_conv_hist = max(0, ssm_d_conv - 1)
    n_embd_r = n_conv_hist * (ssm_d_inner + 2 * ssm_n_group * ssm_d_state)
    n_embd_s = ssm_d_state * ssm_d_inner

    # llama-memory-recurrent.cpp:125-127 (GDN path)
    n_k = ssm_d_state * ssm_n_group
    n_v = ssm_d_inner
    n_gb = ssm_dt_rank
    return n_embd_r, n_embd_s, ssm_d_conv, n_k, n_v, n_gb


def _compute_ple_conv_state(meta: dict[str, Any], arch: str, n_layer: int) -> tuple[int, int, set[int]]:
    """Return (ple_conv_state, ple_win, ple_layer_set) per llama-hparams.cpp:283-290."""
    raw_layers = meta.get(f"{arch}.ple.layers")
    if not raw_layers:
        return 0, 0, set()

    ple_layers = {int(il) for il in raw_layers if 0 <= int(il) < n_layer}
    if not ple_layers:
        return 0, 0, set()

    ngram_size = int(meta.get(f"{arch}.ple.ngram_size", 0) or 0)
    heads_per_ngram = int(meta.get(f"{arch}.ple.heads_per_ngram", 0) or 0)
    conv_kernel = int(meta.get(f"{arch}.ple.conv_kernel", 0) or 0)
    # models/qwen4exp.cpp:116
    ple_n_heads = max(0, ngram_size - 1) * heads_per_ngram
    if ple_n_heads == 0 or conv_kernel <= 0:
        return 0, 0, set()

    n_embd = int(meta.get(f"{arch}.embedding_length", 0) or 0)
    hc_mult = int(meta.get(f"{arch}.hyper_connection.count", 1) or 1)
    # llama-hparams.cpp:288-289: (ple_conv_kernel - 1) * ple_ngram_size * dsv4_hc_mult * n_embd
    ple_win = (conv_kernel - 1) * ngram_size
    conv_state = ple_win * hc_mult * n_embd
    return conv_state, ple_win, ple_layers


# Hybrid architectures whose MTP draft context receives an empty cache in
# llama-model.cpp's hybrid branch (filter_attn still requires ``il < n_layer``,
# so the NextN block is filtered out).  qwen4exp is special-cased there and
# keeps its MTP attention + indexer cache (llama-model.cpp:3489-3498).
_MTP_NO_CACHE_ARCHES: frozenset[str] = frozenset({
    "qwen3next",
    "qwen35",
    "qwen35moe",
    "clover_moe",
    "minimax-01",
    "zonos3",
})

# Archs whose MTP draft context runs dense MLA with no indexer cache
# (llama-model.cpp:3111-3116, "plain attention KV cache (no DSA indexer)").
_MTP_NO_INDEXER_ARCHES: frozenset[str] = frozenset({
    "glm_dsa",
    "deepseek32",
})


def _attention_cache_bytes(
    raw_meta: dict[str, Any],
    arch: str,
    layers: list[int],
    is_recr: list[bool],
    *,
    base_cells: int,
    swa_cells: int,
    n_stream: int,
    swa_full: bool,
    sliding_window: int,
    swa_pattern: Any,
    bpe: float,
    use_indexer: bool,
) -> tuple[float, float, int, int]:
    """Sum attention KV and indexer K cache bytes over ``layers``.

    Mirrors ``llama-kv-cache.cpp:209-210,230-235`` and
    ``llama-memory-hybrid-idx.cpp:52-71`` per selected layer.  Recurrent
    layers never allocate attention/indexer caches.
    """
    idx_head_k = _resolve_indexer_head_k(raw_meta, arch) if use_indexer else 0
    kv_total = 0.0
    idx_total = 0.0
    attn_layers = 0
    indexer_layers = 0

    for layer in layers:
        if is_recr[layer]:
            continue
        attn_layers += 1

        heads = _layer_value(raw_meta, arch, "attention.head_count", layer, 0)
        heads_kv = _layer_value(raw_meta, arch, "attention.head_count_kv", layer, heads)
        head_dim = (int(raw_meta.get(f"{arch}.embedding_length", 0) or 0) // heads) if heads > 0 else 128
        key_len = _layer_value(raw_meta, arch, "attention.key_length", layer, head_dim)
        value_len = _layer_value(raw_meta, arch, "attention.value_length", layer, key_len)

        is_swa = (
            not swa_full
            and sliding_window > 0
            and isinstance(swa_pattern, list)
            and layer < len(swa_pattern)
            and bool(swa_pattern[layer])
        )
        cells = base_cells
        if is_swa:
            key_len = _layer_value(raw_meta, arch, "attention.key_length_swa", layer, key_len)
            value_len = _layer_value(raw_meta, arch, "attention.value_length_swa", layer, value_len)
            cells = swa_cells

        kv_total += cells * n_stream * heads_kv * (key_len + value_len) * bpe

        if idx_head_k > 0:
            # llama-memory-hybrid-idx.cpp:53 (n_head_kv = 1), :56 (n_embd_head_k_full),
            # :62-64 (MLA trick), llama-hparams.cpp:313-317 (is_mla() == true),
            # llama-kv-cache.cpp:163,230-235 (has_v = false -> zero V cache).
            indexer_layers += 1
            idx_total += cells * n_stream * 1 * idx_head_k * bpe

    return kv_total, idx_total, attn_layers, indexer_layers


def _context_cells(
    raw_meta: dict[str, Any], arch: str, ctx: int, n_seq_max: int, kv_unified: bool,
    ubatch: int, swa_full: bool,
) -> tuple[int, int, int, int, Any]:
    """Return ``(base_cells, swa_cells, n_stream, sliding_window, swa_pattern)``."""
    n_seq = max(int(n_seq_max), 1)
    n_stream = 1 if kv_unified else n_seq
    base_cells = _pad256(ctx) if kv_unified else _pad256(_pad256(ctx) // n_seq)

    sliding_window = raw_meta.get(f"{arch}.attention.sliding_window", 0)
    sliding_window = int(sliding_window) if isinstance(sliding_window, int) else 0
    swa_pattern = raw_meta.get(f"{arch}.attention.sliding_window_pattern")
    swa_cells = base_cells
    if not swa_full and sliding_window > 0:
        window_cells = sliding_window * (n_seq if kv_unified else 1) + ubatch
        swa_cells = _pad256(min(base_cells, window_cells))
    return base_cells, swa_cells, n_stream, sliding_window, swa_pattern


def estimate(
    meta: dict[str, Any],
    ctx: int,
    kv_type: str = "q8_0",
    n_seq_max: int = 1,
    ubatch: int = 512,
    spec_n_max: int = 0,
    *,
    kv_unified: bool = False,
    swa_full: bool = False,
    rs_replay: bool | None = None,
) -> dict[str, int]:
    """Estimate KV, indexer, recurrent, and PLE conv state bytes from GGUF metadata.

    Parameters mirror ``llama_context`` / ``llama_memory_hybrid_idx``:
    ``ctx`` is total context length, ``kv_type`` is one of ``KV_BPE``,
    ``n_seq_max`` is max concurrent sequences (``parallel``), ``ubatch`` is
    physical micro-batch size (used for SWA window cell sizing), and
    ``spec_n_max`` is ``draft.n_max`` (maps to ``n_rs_seq`` via
    ``common/common.h:417-428``).
    """
    if kv_type not in KV_BPE:
        raise ValueError(f"Unsupported kv_type {kv_type!r}; expected one of {tuple(KV_BPE)}")
    if ctx <= 0:
        raise ValueError(f"ctx must be positive, got {ctx}")
    if ubatch < 0:
        raise ValueError(f"ubatch must be non-negative, got {ubatch}")
    if spec_n_max < 0:
        raise ValueError(f"spec_n_max must be non-negative, got {spec_n_max}")

    raw_meta = _unwrap_meta(meta)
    arch = str(raw_meta.get("general.architecture", "llama"))
    n_layer_all = int(raw_meta.get(f"{arch}.block_count", 0) or 0)
    if n_layer_all <= 0:
        raise ValueError(f"GGUF metadata lacks a positive {arch}.block_count")

    # llama-model.cpp:1617-1618; llama-hparams.cpp:362-364
    n_layer_nextn = int(raw_meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    if n_layer_nextn < 0 or n_layer_nextn > n_layer_all:
        raise ValueError(f"Invalid {arch}.nextn_predict_layers={n_layer_nextn} for block_count={n_layer_all}")
    n_layer = n_layer_all - n_layer_nextn

    # Layer slot expansion: dense inkling2_loop visits looped layers once per pass
    # (matches cohercer.compute_kv_cache_bytes).
    is_recr = _resolve_recurrent_flags(raw_meta, arch, n_layer)
    has_recurrent = any(is_recr)
    slots = list(range(n_layer))
    if arch == "inkling2_loop" and not has_recurrent:
        start = int(raw_meta.get(f"{arch}.loop.start", 0) or 0)
        end = int(raw_meta.get(f"{arch}.loop.end", 0) or 0)
        passes = int(raw_meta.get(f"{arch}.loop.count", 1) or 1)
        if 0 <= start < end <= n_layer:
            slots.extend(list(range(start, end)) * max(passes - 1, 0))

    # Context cell counts (llama-context.cpp:424-440; llama-kv-cache.cpp:85).
    base_cells, swa_cells, n_stream, sliding_window, swa_pattern = _context_cells(
        raw_meta, arch, ctx, n_seq_max, kv_unified, ubatch, swa_full,
    )
    n_seq = max(int(n_seq_max), 1)

    bpe = KV_BPE[kv_type]

    # 1. Attention KV cache (llama-kv-cache.cpp:209-210,230-235)
    #    and Indexer K-only cache (llama-memory-hybrid-idx.cpp:52-64,68-71).
    kv_total, idx_total, attn_layers, indexer_layers = _attention_cache_bytes(
        raw_meta,
        arch,
        slots,
        is_recr,
        base_cells=base_cells,
        swa_cells=swa_cells,
        n_stream=n_stream,
        swa_full=swa_full,
        sliding_window=sliding_window,
        swa_pattern=swa_pattern,
        bpe=bpe,
        use_indexer=True,
    )

    kv_bytes = int(math.ceil(kv_total))
    indexer_bytes = int(math.ceil(idx_total))

    # 2. Recurrent state + PLE conv history (llama-model.cpp:3151-3156,
    #    llama-memory-recurrent.cpp:38,107-148).
    recurrent_layers = sum(1 for layer in slots if is_recr[layer])
    n_rs_seq = int(spec_n_max)
    use_replay = (
        (arch in RS_REPLAY_ARCHES if rs_replay is None else bool(rs_replay))
        and n_rs_seq > 0
    )
    # llama-model.cpp:3153: rs_size = std::max((uint32_t) 1, cparams.n_seq_max)
    rs_size = n_seq
    # llama-memory-recurrent.cpp:109,113
    n_pend = n_rs_seq + 1
    n_rows = rs_size if use_replay else rs_size * (1 + n_rs_seq)

    recurrent_bytes = 0
    if recurrent_layers > 0:
        n_embd_r, n_embd_s, ssm_d_conv, n_k, n_v, n_gb = _compute_recurrent_dims(raw_meta, arch)
        if use_replay:
            # llama-memory-recurrent.cpp:110-115,121-137
            n_hist = max(1, ssm_d_conv - 1)
            n_ch = n_embd_r // n_hist
            n_embd_r_eff = n_ch * (max(0, ssm_d_conv - 1) + n_pend)
            per_layer_rs = (n_embd_r_eff + n_embd_s) * n_rows * _F32_BYTES
            per_layer_sp = (n_k + n_v + 2 * n_gb) * n_pend * rs_size * _F32_BYTES
            recurrent_bytes = recurrent_layers * (per_layer_rs + per_layer_sp)
        else:
            # llama-memory-recurrent.cpp:114-115
            recurrent_bytes = recurrent_layers * (n_embd_r + n_embd_s) * n_rows * _F32_BYTES

    ple_conv_bytes = 0
    ple_layers = 0
    ple_conv_state, ple_win, ple_layer_set = _compute_ple_conv_state(raw_meta, arch, n_layer)
    if ple_conv_state > 0:
        # llama-memory-recurrent.cpp:140-148: only layers passing filter_recr and is_ple
        ple_layers = sum(1 for layer in slots if is_recr[layer] and layer in ple_layer_set)
        if ple_layers > 0:
            if use_replay and ple_win > 0:
                n_embd_p = (ple_conv_state // ple_win) * (ple_win + n_pend)
            else:
                n_embd_p = ple_conv_state
            ple_conv_bytes = ple_layers * n_embd_p * n_rows * _F32_BYTES

    total_bytes = kv_bytes + indexer_bytes + recurrent_bytes + ple_conv_bytes
    return {
        "kv_bytes": kv_bytes,
        "indexer_bytes": indexer_bytes,
        "recurrent_bytes": recurrent_bytes,
        "ple_conv_bytes": ple_conv_bytes,
        "attn_layers": attn_layers,
        "recurrent_layers": recurrent_layers,
        "indexer_layers": indexer_layers,
        "ple_layers": ple_layers,
        "total_bytes": total_bytes,
    }


def estimate_mtp(
    meta: dict[str, Any],
    ctx: int,
    kv_type: str = "f16",
    n_seq_max: int = 1,
    ubatch: int = 512,
    *,
    kv_unified: bool = False,
    swa_full: bool = False,
) -> dict[str, int]:
    """Estimate the MTP/NextN *draft context* KV cache.

    ``common/speculative.cpp:3247`` creates the draft context with
    ``ctx_type = LLAMA_CONTEXT_TYPE_MTP`` and ``n_ctx = llama_n_ctx(ctx_tgt)``;
    ``llama-model.cpp:3489-3498`` then gives it a cache holding only the MTP
    block (``il >= n_layer``): its attention and, on ``qwen4exp``, its indexer.
    The same context forces ``filter_recr = false`` and ``n_rs_seq = 0``
    (``speculative.cpp:3250``), so it never allocates recurrent or PLE state.

    The draft context uses ``speculative.draft.cache_type_k/v`` (default F16;
    ``common/common.h:344-345``, ``common/arg.cpp:4173-4192``), *not* the
    target's ``-ctk/-ctv``.  ``kv_type`` is the wider of the two draft types.
    """
    if kv_type not in KV_BPE:
        raise ValueError(f"Unsupported kv_type {kv_type!r}; expected one of {tuple(KV_BPE)}")
    if ctx <= 0:
        raise ValueError(f"ctx must be positive, got {ctx}")
    if ubatch < 0:
        raise ValueError(f"ubatch must be non-negative, got {ubatch}")

    empty = {
        "kv_bytes": 0,
        "indexer_bytes": 0,
        "recurrent_bytes": 0,
        "ple_conv_bytes": 0,
        "attn_layers": 0,
        "recurrent_layers": 0,
        "indexer_layers": 0,
        "ple_layers": 0,
        "total_bytes": 0,
    }

    raw_meta = _unwrap_meta(meta)
    arch = str(raw_meta.get("general.architecture", "llama"))
    n_layer_all = int(raw_meta.get(f"{arch}.block_count", 0) or 0)
    if n_layer_all <= 0:
        raise ValueError(f"GGUF metadata lacks a positive {arch}.block_count")
    n_layer_nextn = int(raw_meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    if n_layer_nextn < 0 or n_layer_nextn > n_layer_all:
        raise ValueError(f"Invalid {arch}.nextn_predict_layers={n_layer_nextn} for block_count={n_layer_all}")
    if n_layer_nextn == 0:
        return empty
    if arch in _MTP_NO_CACHE_ARCHES:
        return empty

    n_layer = n_layer_all - n_layer_nextn
    base_cells, swa_cells, n_stream, sliding_window, swa_pattern = _context_cells(
        raw_meta, arch, ctx, n_seq_max, kv_unified, ubatch, swa_full,
    )
    bpe = KV_BPE[kv_type]
    layers = list(range(n_layer, n_layer_all))
    # The MTP draft context never holds recurrent layers (llama.cpp:
    # filter_recr = false for qwen4exp, il < n_layer elsewhere).
    is_recr = [False] * n_layer_all
    kv_total, idx_total, attn_layers, indexer_layers = _attention_cache_bytes(
        raw_meta,
        arch,
        layers,
        is_recr,
        base_cells=base_cells,
        swa_cells=swa_cells,
        n_stream=n_stream,
        swa_full=swa_full,
        sliding_window=sliding_window,
        swa_pattern=swa_pattern,
        bpe=bpe,
        use_indexer=arch not in _MTP_NO_INDEXER_ARCHES,
    )

    kv_bytes = int(math.ceil(kv_total))
    indexer_bytes = int(math.ceil(idx_total))
    return {
        **empty,
        "kv_bytes": kv_bytes,
        "indexer_bytes": indexer_bytes,
        "attn_layers": attn_layers,
        "indexer_layers": indexer_layers,
        "total_bytes": kv_bytes + indexer_bytes,
    }


def estimate_checkpoint(
    meta: dict[str, Any],
    kv_type: str = "q8_0",
    *,
    swa_full: bool = False,
    spec_n_max: int = 0,
) -> dict[str, int]:
    """Estimate the RAM one llama-server context checkpoint holds.

    llama-server saves checkpoints with
    ``llama_state_seq_get_size_ext(..., LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)``
    (``common/common.cpp:2454-2470``, ``src/llama-context.cpp:4141-4147``) and
    keeps up to ``n_ctx_checkpoints`` of them per slot
    (``tools/server/server-context.cpp:2712-2780``). That serialization writes:

    * one recurrent cell per sequence for every recurrent layer, all F32
      (``llama_memory_recurrent::state_write``,
      ``src/llama-memory-recurrent.cpp:846-1080``), plus its PLE conv history;
    * for SWA layers only, the K/V cells inside the sliding window
      (``llama_kv_cache::state_write``; full-attention caches write nothing
      under ``PARTIAL_ONLY``, ``src/llama-kv-cache.cpp:2361-2376``). The
      qwen4exp indexer cache is a full-attention ``llama_kv_cache`` and is
      skipped the same way (``src/llama-memory-hybrid-idx.cpp:254-261``).

    Checkpoints are independent of ``--cache-ram``: they live in the slot's
    prompt, and prompt-cache entries reference them, so their bytes are charged
    on top of the prompt-cache limit. Models without recurrent layers and
    without SWA never create checkpoints (``common_context_can_seq_rm`` stays
    ``PART``, ``tools/server/server-context.cpp:4366-4380``) and estimate 0.
    """
    if kv_type not in KV_BPE:
        raise ValueError(f"Unsupported kv_type {kv_type!r}; expected one of {tuple(KV_BPE)}")
    if spec_n_max < 0:
        raise ValueError(f"spec_n_max must be non-negative, got {spec_n_max}")

    raw_meta = _unwrap_meta(meta)
    arch = str(raw_meta.get("general.architecture", "llama"))
    n_layer_all = int(raw_meta.get(f"{arch}.block_count", 0) or 0)
    if n_layer_all <= 0:
        raise ValueError(f"GGUF metadata lacks a positive {arch}.block_count")
    n_layer_nextn = int(raw_meta.get(f"{arch}.nextn_predict_layers", 0) or 0)
    if n_layer_nextn < 0 or n_layer_nextn > n_layer_all:
        raise ValueError(f"Invalid {arch}.nextn_predict_layers={n_layer_nextn} for block_count={n_layer_all}")
    n_layer = n_layer_all - n_layer_nextn

    is_recr = _resolve_recurrent_flags(raw_meta, arch, n_layer)
    if not any(is_recr) and not _has_swa_layers(raw_meta, arch, n_layer, is_recr, swa_full):
        return {
            "recurrent_bytes": 0,
            "ple_conv_bytes": 0,
            "swa_bytes": 0,
            "recurrent_layers": 0,
            "swa_layers": 0,
            "total_bytes": 0,
        }

    slots = list(range(n_layer))
    if arch == "inkling2_loop" and not any(is_recr):
        # Same layer-slot expansion as estimate(): looped blocks are visited
        # once per pass, so their SWA caches exist once per pass.
        start = int(raw_meta.get(f"{arch}.loop.start", 0) or 0)
        end = int(raw_meta.get(f"{arch}.loop.end", 0) or 0)
        passes = int(raw_meta.get(f"{arch}.loop.count", 1) or 1)
        if 0 <= start < end <= n_layer:
            slots.extend(list(range(start, end)) * max(passes - 1, 0))

    recurrent_layers = sum(1 for layer in slots if is_recr[layer])
    recurrent_bytes = 0
    ple_conv_bytes = 0
    if recurrent_layers > 0:
        n_embd_r, n_embd_s, _ssm_d_conv, _n_k, _n_v, _n_gb = _compute_recurrent_dims(raw_meta, arch)
        if n_embd_r + n_embd_s <= 0:
            raise ValueError(f"{arch} has recurrent layers but no ssm/conv state dimensions")
        # One cell carries one row of r/s state plus, with rs_replay, its
        # pending delta/decay rows (state_write_data per cell range).
        per_layer = (n_embd_r + n_embd_s + _rs_replay_cell_elements(raw_meta, arch, spec_n_max)) * _F32_BYTES
        recurrent_bytes = recurrent_layers * per_layer

        ple_conv_state, _ple_win, ple_layer_set = _compute_ple_conv_state(raw_meta, arch, n_layer)
        ple_layers = sum(1 for layer in slots if is_recr[layer] and layer in ple_layer_set)
        ple_conv_bytes = ple_layers * ple_conv_state * _F32_BYTES

    bpe = KV_BPE[kv_type]
    sliding_window = int(raw_meta.get(f"{arch}.attention.sliding_window", 0) or 0)
    swa_pattern = raw_meta.get(f"{arch}.attention.sliding_window_pattern")
    swa_bytes = 0
    swa_layers = 0
    if sliding_window > 0 and not swa_full and isinstance(swa_pattern, list):
        for layer in slots:
            if is_recr[layer] or layer >= len(swa_pattern) or not bool(swa_pattern[layer]):
                continue
            heads = _layer_value(raw_meta, arch, "attention.head_count", layer, 0)
            heads_kv = _layer_value(raw_meta, arch, "attention.head_count_kv", layer, heads)
            head_dim = (int(raw_meta.get(f"{arch}.embedding_length", 0) or 0) // heads) if heads > 0 else 128
            key_len = _layer_value(raw_meta, arch, "attention.key_length_swa", layer, head_dim)
            value_len = _layer_value(raw_meta, arch, "attention.value_length_swa", layer, key_len)
            # state_write keeps only unmasked (in-window) cells of one stream.
            swa_bytes += int(math.ceil(sliding_window * heads_kv * (key_len + value_len) * bpe))
            swa_layers += 1

    return {
        "recurrent_bytes": int(recurrent_bytes),
        "ple_conv_bytes": int(ple_conv_bytes),
        "swa_bytes": int(swa_bytes),
        "recurrent_layers": recurrent_layers,
        "swa_layers": swa_layers,
        "total_bytes": int(recurrent_bytes + ple_conv_bytes + swa_bytes),
    }


def _has_swa_layers(
    raw_meta: dict[str, Any],
    arch: str,
    n_layer: int,
    is_recr: list[bool],
    swa_full: bool,
) -> bool:
    """True when at least one non-recurrent trunk layer uses a sliding window."""
    if swa_full:
        return False
    sliding_window = int(raw_meta.get(f"{arch}.attention.sliding_window", 0) or 0)
    pattern = raw_meta.get(f"{arch}.attention.sliding_window_pattern")
    if sliding_window <= 0 or not isinstance(pattern, list):
        return False
    return any((not is_recr[layer]) and layer < len(pattern) and bool(pattern[layer]) for layer in range(n_layer))


def _rs_replay_cell_elements(raw_meta: dict[str, Any], arch: str, spec_n_max: int) -> int:
    """Pending rs_replay elements written per checkpoint cell (0 without MTP)."""
    if spec_n_max <= 0 or arch not in RS_REPLAY_ARCHES:
        return 0
    _n_embd_r, _n_embd_s, _ssm_d_conv, n_k, n_v, n_gb = _compute_recurrent_dims(raw_meta, arch)
    return n_k + n_v + 2 * n_gb
