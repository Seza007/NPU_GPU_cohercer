"""UMA budget and prefill model for the ggml-xdna v2 co-execution plan.

Work package WP-07 (``docs/v2_parallel_cohercer_plan_r2.md``, sections 4 and 5).
Pure functions only: no I/O, no environment reads, no hardware access, and no
import of ``cohercer.py``.

The machine has one 22.75 GiB pool shared by RAM, the ``XDNA_Host`` mappings and
GTT (plan section 4).  A byte therefore has to be paid for twice when it is
resident twice, and GTT-resident pages are still host pages.  ``fits`` charges
every byte count to RAM and, where a cap applies, to its own cap too.  The plan
treats any resulting double count as an upper bound on "other" (Y1 N8).

Units
-----
* ``ram_total``, ``gtt_cap``, ``host_bytes``, ``gtt_bytes``, ``kv``, ``compute``,
  ``replica`` and ``vk_prealloc`` are **bytes**.
* ``other_floor`` and ``margin`` are **GiB**; ``other_floor_gib()`` returns one
  directly, so ``fits(..., other_floor=other_floor_gib(), margin=1.0)``.
* the returned slack is **GiB**, as the plan writes its budget.
"""

from __future__ import annotations

import math
from typing import Mapping

GIB = 1024 ** 3

_OTHER_FLOOR_GIB = 3.5
_FREE_MARGIN_GIB = 1.0

# Layer-rate keys of the per-layer prefill model used by choose_ngl_replica.
_RATE_KEYS = ("gpu", "npu", "co")


def other_floor_gib() -> float:
    """The "other" floor in GiB while agents or builds run [E, plan section 4]."""
    return _OTHER_FLOOR_GIB


def fits(
    ram_total: float,
    gtt_cap: float,
    host_bytes: float = 0.0,
    gtt_bytes: float = 0.0,
    kv: float = 0.0,
    compute: float = 0.0,
    replica: float = 0.0,
    vk_prealloc: float = 0.0,
    other_floor: float | None = None,
    margin: float | None = None,
) -> tuple[bool, float]:
    """Whether a configuration fits RAM and GTT, and the tighter slack in GiB.

    ``host_bytes`` and ``gtt_bytes`` are both charged to RAM (UMA).  ``gtt_bytes``
    is whatever the GPU share holds -- weights, KV and compute buffers alike, as
    the caller sees fit -- because it is charged to the GTT cap too.  ``replica``
    is charged to RAM and GTT because it duplicates host weights.  The "other"
    floor and the free margin are charged to RAM only.

    Returns ``(ok, slack_gib)`` where ``slack_gib`` is the smaller of the RAM and
    GTT headroom, so a negative slack names the binding resource.
    """
    values = {
        "ram_total": ram_total, "gtt_cap": gtt_cap, "host_bytes": host_bytes,
        "gtt_bytes": gtt_bytes, "kv": kv, "compute": compute,
        "replica": replica, "vk_prealloc": vk_prealloc,
        "other_floor": _OTHER_FLOOR_GIB if other_floor is None else other_floor,
        "margin": _FREE_MARGIN_GIB if margin is None else margin,
    }
    for name, value in values.items():
        number = float(value)
        if not math.isfinite(number) or number < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {value!r}")
    floor_gib = float(values["other_floor"])
    margin_gib = float(values["margin"])

    ram_used = (
        float(host_bytes)
        + float(gtt_bytes)
        + float(kv)
        + float(compute)
        + float(replica)
        + float(vk_prealloc)
        + (floor_gib + margin_gib) * GIB
    )
    gtt_used = float(gtt_bytes) + float(replica) + float(vk_prealloc)

    slack = min(float(ram_total) - ram_used, float(gtt_cap) - gtt_used)
    return slack >= 0.0, slack / GIB


def whole_model_prefill_speedup(
    t_gpu_layers: float, t_host_layers: float, co_fraction: float
) -> float:
    """Prefill speedup when a co-engine takes ``co_fraction`` of host-layer time.

    ``co_fraction`` is the fraction of host-layer time the co-engine removes
    (plan section 1: "1 - 0.53*f"), not the share of layers that move.  With
    ``co_fraction == 0`` the result is exactly 1.0.
    """
    t_gpu = float(t_gpu_layers)
    t_host = float(t_host_layers)
    f = float(co_fraction)
    if not 0.0 <= f <= 1.0:
        raise ValueError(f"co_fraction must be in [0, 1], got {co_fraction!r}")
    if t_gpu < 0.0 or t_host < 0.0:
        raise ValueError("layer times must be non-negative")
    base = t_gpu + t_host
    if base <= 0.0:
        return 1.0
    return base / (t_gpu + t_host * (1.0 - f))


def choose_ngl_replica(
    per_layer_bytes: float,
    ffn_up_bytes_per_layer: float,
    n_layers: int,
    rates: Mapping[str, float],
    caps: Mapping[str, float],
) -> tuple[int, int, float]:
    """Pick ``(ngl, replica_layers)`` maximising predicted prefill speedup.

    Model, per plan sections 1 and 4:

    * a layer's work is proportional to ``per_layer_bytes``;
    * ``ngl`` layers run on the GPU at ``rates["gpu"]``, the remaining
      ``n_layers - ngl`` on the NPU at ``rates["npu"]``;
    * a replica covers the ``ffn_up`` part of a host layer, a fraction
      ``ffn_up_bytes_per_layer / per_layer_bytes`` of its work, and that part
      then runs on the NPU and the co-engine concurrently, so it takes
      ``W / (r_npu + r_co)`` instead of ``W / r_npu``.  Replicas are only placed
      on host layers, so ``replica_layers <= n_layers - ngl``;
    * a replica is charged to RAM and GTT by :func:`fits`, so it competes with
      GPU blocks for the GTT cap -- that is why ``ngl`` falls when replicas rise.

    ``caps`` holds bytes for ``ram_total``/``gtt_cap``/``kv``/``compute``/
    ``vk_prealloc``/``fixed_host``/``fixed_gpu`` (the last two default to 0.0 and
    cover embeddings and the output projection, which are not per-layer), and
    GiB for ``other_floor``/``margin`` (defaulted to :func:`other_floor_gib`).

    ``est_speedup`` is the predicted prefill speedup against the best
    replica-free configuration that also fits, so it is the number the go/no-go
    rule compares with 1.05.  Ties prefer the larger ``ngl``, then fewer
    replicas.  If no configuration fits, returns ``(0, 0, 0.0)``.
    """
    n = int(n_layers)
    if n <= 0:
        raise ValueError(f"n_layers must be positive, got {n_layers!r}")

    r_gpu, r_npu, r_co = (float(rates[key]) for key in _RATE_KEYS)
    if min(r_gpu, r_npu, r_co) <= 0.0:
        raise ValueError("rates must all be positive")

    per_layer = float(per_layer_bytes)
    ffn_up = float(ffn_up_bytes_per_layer)
    alpha = 0.0 if per_layer <= 0.0 else min(1.0, max(0.0, ffn_up / per_layer))

    ram_total = float(caps["ram_total"])
    gtt_cap = float(caps["gtt_cap"])
    kv = float(caps.get("kv", 0.0))
    compute = float(caps.get("compute", 0.0))
    vk_prealloc = float(caps.get("vk_prealloc", 0.0))
    other_floor = float(caps.get("other_floor", _OTHER_FLOOR_GIB))
    margin = float(caps.get("margin", _FREE_MARGIN_GIB))
    fixed_host = float(caps.get("fixed_host", 0.0))
    fixed_gpu = float(caps.get("fixed_gpu", 0.0))

    def predicted_time(ngl: int, replica_layers: int) -> float:
        t = ngl / r_gpu + (n - ngl) / r_npu
        if replica_layers:
            t -= replica_layers * alpha * (1.0 / r_npu - 1.0 / (r_npu + r_co))
        return t

    best = None  # (time, ngl, replica_layers)
    best_base = None  # min time over replica-free configurations
    for ngl in range(n + 1):
        host_layers = n - ngl
        gpu_bytes = fixed_gpu + ngl * per_layer
        host_bytes = fixed_host + host_layers * per_layer
        for replica_layers in range(host_layers + 1):
            ok, _ = fits(
                ram_total,
                gtt_cap,
                host_bytes,
                gpu_bytes,
                kv,
                compute,
                replica_layers * ffn_up,
                vk_prealloc,
                other_floor,
                margin,
            )
            if not ok:
                continue
            t = predicted_time(ngl, replica_layers)
            if t <= 0.0:
                continue
            key = (t, -ngl, replica_layers)
            if best is None or key < best[0]:
                best = (key, ngl, replica_layers)
            if replica_layers == 0 and (best_base is None or t < best_base):
                best_base = t

    if best is None:
        return (0, 0, 0.0)
    _, ngl, replica_layers = best
    est = 1.0 if not best_base else best_base / best[0][0]
    return (ngl, replica_layers, est)
