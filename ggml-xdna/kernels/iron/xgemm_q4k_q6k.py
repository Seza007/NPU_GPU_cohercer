#!/usr/bin/env python3
"""IRON K3a native-GGUF quantized GEMM generator (AIE2P `npu2`, mlir-aie >= 1.4).

    C[M, N] (FP32) = A[M, K] (BF16) * dequant(B)[N, K]^T,   B = NATIVE GGUF blocks

Weights stream from host `XDNA_Host` memory with ZERO repacking (R-2):
  q4_k : block_q4_K 144 B / 256 w   (36 words, aligned)       n_core = 32
  q5_k : block_q5_K 176 B / 256 w   (44 words, aligned)       n_core = 32
  q6_k : block_q6_K 210 B / 256 w   (52.5 words, ALIGNMENT HAZARD)
         n_core = 32 (N_macro 256, "NH=16") or n_core = 16 (N_macro 128, "NH=8")

Dataflow (same as K1): core (row r, col c) owns C[mb*4*m + r*m : +m, g*n_core : +n_core],
A broadcast per row, B broadcast per column (to the 4 rows), K streamed.

Q6_K alignment scheme (review 2.3 #1, generalised to every K, odd K/256 included):
  Block (row n, kb) starts at byte s = 210*(n*nb + kb); s % 4 is 0 or 2. Shim BDs
  therefore fetch 53-word (212 B) windows starting at word floor(s/4); the core
  skips `off = 2*((rho*nb + kappa) & 1)` bytes. For fixed kappa = kb & 1 the
  window start is AFFINE in (kb-pair i, row-parity rho, row-pair j):
      W = base + 105*i + s_rho(kappa)*rho + 105*nb*j        (words)
  with s_rho(kappa) = W(1,kappa) - W(0,kappa) = 52*nb + floor((nb+kappa)/2) - floor(kappa/2).
  One L1 object = (even rows | odd rows) windows of ONE superblock index:
      2*NH*212 B = 6784 B (n_core 32) / 3392 B (n_core 16, = 16*210 + 32 B align pad).
  K order on the NPU is kappa-major (all even kb, then all odd kb): the A stream uses
  the same permutation, K-summation order does not matter. A shape with nb = K/256
  odd needs one extra tail BD (kb = nb-1 is even); 2*nb*210 is a multiple of 4 so
  no row pair straddles a word boundary - this is the "2-row coalesced ShimDMA".

L1 budget (double-buffered fifos, m_core=64): q4_k 46 KB, q5_k 48 KB, q6_k n_core=32
  58 KB (> 52 KB -> use m_core=32), q6_k n_core=16 37 KB.
"""

import argparse
import sys
from dataclasses import dataclass

from _iron_common import (
    AIE2P_L1_BYTES,
    HAVE_IRON,
    NPU2_ROWS,
    add_output_args,
    bf16_dtype,
    kobj,
    run_cli,
)

K_CORE = 64
MAX_M_MACRO_4COL = 128
# Per-core stack, measured by aiecc (--measure-stack-size): q4_k 8896 B, q5_k 10176 B.
STACK_SIZE = {"q4_k": 0x2400, "q5_k": 0x2800, "q6_k": 0x2400}

if HAVE_IRON:
    import aie.iron as iron
    import numpy as np
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import Kernel


@dataclass(frozen=True)
class Fmt:
    name: str
    block_bytes: int
    obj: str           # kernel object file
    kernel_stem: str   # xgemm_<stem>_core_...
    flat: bool         # True: block is a whole number of words (q4_k / q5_k)


FORMATS = {
    "q4_k": Fmt("q4_k", 144, "deq_q4k.o", "q4k", True),
    "q5_k": Fmt("q5_k", 176, "deq_q5k.o", "q5k", True),
    "q6_k": Fmt("q6_k", 210, "deq_q6k.o", "q6k", False),
}
WIN_BYTES = 212  # q6_k aligned window (53 words)


def n_half(n_core):
    return n_core // 2


def b_obj_bytes(fmt, n_core):
    return n_core * fmt.block_bytes if fmt.flat else n_core * WIN_BYTES


def l1_footprint_bytes(fmt, m_core, n_core):
    a = 2 * m_core * K_CORE * 2
    b = 2 * b_obj_bytes(fmt, n_core)
    c = 2 * m_core * n_core * 4
    scratch = K_CORE * (n_core if fmt.flat else n_half(n_core)) * 2 + 1024
    acc = 2 * m_core * n_half(n_core) * 4 if not fmt.flat else 0           # static even/odd accumulators
    realign = n_core * 224 if not fmt.flat else 0                          # g_q6k_blk (16B-aligned row copies)
    return a + b + c + scratch + acc + realign


def validate(dtype, M, N, K, cols, m_core, n_core):
    if dtype not in FORMATS:
        raise ValueError(f"unsupported dtype {dtype!r}; supported {sorted(FORMATS)} (q8_0/q4_0 are K3x, M4)")
    fmt = FORMATS[dtype]
    if cols not in (4, 8):
        raise ValueError(f"cols must be 4 or 8, got {cols}")
    if m_core not in (32, 64):
        raise ValueError(f"m_core must be 32 or 64, got {m_core}")
    if fmt.flat and n_core != 32:
        raise ValueError(f"{dtype} requires n_core=32")
    if not fmt.flat and n_core not in (16, 32):
        raise ValueError("q6_k supports n_core = 16 (N_macro 128) or 32 (N_macro 256)")
    m_macro = NPU2_ROWS * m_core
    if cols == 4 and m_macro > MAX_M_MACRO_4COL:
        raise ValueError(f"4-column partition: M_macro={m_macro} > {MAX_M_MACRO_4COL} (MemTile SRAM); use m_core=32")
    n_macro = cols * n_core
    if M <= 0 or M % m_macro:
        raise ValueError(f"M={M} must be a positive multiple of M_macro={m_macro}")
    if N <= 0 or N % n_macro:
        raise ValueError(f"N={N} must be a positive multiple of N_macro={n_macro}")
    if K <= 0 or K % 256:
        raise ValueError(f"K={K} must be a positive multiple of 256 (one super-block)")
    fp = l1_footprint_bytes(fmt, m_core, n_core)
    if fp > AIE2P_L1_BYTES - 12 * 1024:
        raise ValueError(
            f"{dtype} m_core={m_core} n_core={n_core}: L1 footprint {fp} B > 52 KB budget; "
            f"use m_core=32 or (q6_k) n_core=16"
        )


def describe(dtype, M, N, K, cols, m_core, n_core, fast_math=False):
    fmt = FORMATS[dtype]
    nb = K // 256
    d = {
        "device": "npu2", "dtype": dtype, "M": M, "N": N, "K": K, "cols": cols, "rows": NPU2_ROWS,
        "m_core": m_core, "k_core": K_CORE, "n_core": n_core,
        "M_macro": NPU2_ROWS * m_core, "N_macro": cols * n_core,
        "block_bytes": fmt.block_bytes, "nb_per_row": nb, "row_bytes": nb * fmt.block_bytes,
        "b_object_bytes": b_obj_bytes(fmt, n_core),
        "fast_math": bool(fast_math and dtype == "q4_k"),
        "l1_footprint_bytes": l1_footprint_bytes(fmt, m_core, n_core), "l1_capacity_bytes": AIE2P_L1_BYTES,
        "kernel_abi": "MLIR_AIE(opcode=3, instr, n_words, A bf16[M,K], B native GGUF bytes[N*nb*block_bytes], C f32[M,N])",
    }
    if not fmt.flat:
        d.update({"odd_nb": bool(nb % 2), "dma_scheme": "aligned 53-word windows, even/odd row halves, kappa-major K order",
                  "coalesce_2r": bool(nb % 2), "two_nb1_mod4": (2 * nb * 210) % 4})
    return d


# ---------------------------------------------------------------------------------------------
if HAVE_IRON:

    @iron.jit
    def xgemm_quant(
        A: In, B: In, C: Out, *,
        dtype: CompileTime[str], M: CompileTime[int], N: CompileTime[int], K: CompileTime[int],
        cols: CompileTime[int], m_core: CompileTime[int], n_core: CompileTime[int],
        fast_math: CompileTime[bool] = False,
    ):
        return _design(A, B, C, dtype, M, N, K, cols, m_core, n_core, fast_math)


def _q6_window_word(n0, rho, kappa, nb):
    """Start word of the 53-word window of row n0+rho, block kappa (n0 even)."""
    idx = n0 * nb + rho * nb + kappa
    return 52 * idx + idx // 2


def _design(A, B, C, dtype, M, N, K, cols, m_core, n_core, fast_math=False):
    fmt = FORMATS[dtype]
    bf16 = bf16_dtype()
    m, k = m_core, K_CORE
    rows = NPU2_ROWS
    depth = 2
    nb = K // 256
    n_shim_a = min(rows, cols)
    n_strips = N // (cols * n_core)
    n_rb = M // (m * rows)
    nh = n_half(n_core)

    A_l1 = np.ndarray[(m, k), np.dtype[bf16]]
    C_l1 = np.ndarray[(m, n_core), np.dtype[np.float32]]
    obj_bytes = b_obj_bytes(fmt, n_core)
    B_l1 = np.ndarray[(obj_bytes,), np.dtype[np.uint8]]
    A_l2 = np.ndarray[(m * k,), np.dtype[bf16]]
    C_l2 = np.ndarray[(m * n_core * rows,), np.dtype[np.float32]]

    use_tiled_q4k = (dtype == "q4_k")
    use_bfp16 = bool(fast_math and use_tiled_q4k)
    a_tile_tap = TensorAccessPattern.full((m, k)).tile((8, 8) if use_bfp16 else (4, 8)) if use_tiled_q4k else None
    c_tile_tap = TensorAccessPattern.full((m, n_core)).tile((8, 8) if use_bfp16 else (4, 8)) if use_tiled_q4k else None

    mm_obj = kobj("mm_bf16.o")
    q_obj = kobj(fmt.obj)
    zero_name = "zero_f32_64x32" if m == 64 else "zero_f32_32x32"
    tag = f"{m}x64x{n_core}"
    if fmt.flat:
        zero = Kernel(zero_name, mm_obj, [C_l1])
        if use_bfp16:
            kern_name = f"xgemm_q4k_bfp16_{m}x64x32"
        elif use_tiled_q4k:
            kern_name = f"xgemm_q4k_tiled_{m}x64x32"
        else:
            kern_name = f"xgemm_{fmt.kernel_stem}_core_{m}x64x32"
        mm = Kernel(kern_name, q_obj, [A_l1, B_l1, np.int32, C_l1])
    else:
        zero_acc = Kernel(f"q6k_zero_acc_{m}x{nh}", q_obj, [])
        mm = Kernel(f"xgemm_q6k_core_{tag}", q_obj, [A_l1, B_l1, np.int32, np.int32, np.int32])
        store_c = Kernel(f"q6k_store_c_{m}x{n_core}", q_obj, [C_l1])

    # ---- fifos --------------------------------------------------------------------------
    A_l3l2 = [ObjectFifo(A_l2, name=f"A_L3L2_{i}", depth=depth) for i in range(n_shim_a)]
    A_l2l1 = [f.cons().forward(obj_type=A_l1, name=f"A_L2L1_{i}", to_stream=a_tile_tap)
              for i, f in enumerate(A_l3l2)]
    B_l3l2, B_l2l1, C_l2l3 = [], [], []
    C_l1l2 = [[] for _ in range(rows)]
    for c in range(cols):
        bf = ObjectFifo(B_l1, name=f"B_L3L2_{c}", depth=depth)
        B_l3l2.append(bf)
        B_l2l1.append(bf.cons().forward(obj_type=B_l1, name=f"B_L2L1_{c}"))
        cf = ObjectFifo(C_l2, name=f"C_L2L3_{c}", depth=depth)
        C_l2l3.append(cf)
        tmp = cf.prod().join(
            [m * n_core * r for r in range(rows)], obj_types=[C_l1] * rows,
            names=[f"C_L1L2_{c}_{r}" for r in range(rows)], depths=[depth] * rows,
            from_stream=[c_tile_tap] * rows if c_tile_tap is not None else None,
        )
        for r in range(rows):
            C_l1l2[r].append(tmp[r])

    # ---- core programs ------------------------------------------------------------------
    n_tiles = n_rb * n_strips   # output tiles per core

    if fmt.flat:
        def core_fn(in_a, in_b, out_c, zk, mmk):
            for _ in range_(n_tiles):
                ec = out_c.acquire(1)
                zk(ec)
                for _ in range_(nb):
                    eb = in_b.acquire(1)
                    for sub in range(4):
                        ea = in_a.acquire(1)
                        mmk(ea, eb, sub, ec)
                        in_a.release(1)
                    in_b.release(1)
                out_c.release(1)
        args = lambda r, c: [A_l2l1[r].cons(), B_l2l1[c].cons(), C_l1l2[r][c].prod(), zero, mm]
    else:
        pairs = [(nb + 1) // 2, nb // 2]   # kb-pairs available for kappa = 0, 1
        offs = {(rho, kap): 2 * ((rho * nb + kap) & 1) for rho in (0, 1) for kap in (0, 1)}

        def core_fn(in_a, in_b, out_c, zacc, mmk, store):
            for _ in range_(n_tiles):
                zacc()
                for kap in (0, 1):
                    if pairs[kap] == 0:
                        continue
                    for _ in range_(pairs[kap]):
                        eb = in_b.acquire(1)
                        for sub in range(4):
                            ea = in_a.acquire(1)
                            mmk(ea, eb, sub, offs[(0, kap)], offs[(1, kap)])
                            in_a.release(1)
                        in_b.release(1)
                ec = out_c.acquire(1)
                store(ec)
                out_c.release(1)
        args = lambda r, c: [A_l2l1[r].cons(), B_l2l1[c].cons(), C_l1l2[r][c].prod(), zero_acc, mm, store_c]

    workers = Worker.grid(rows, cols, lambda r, c: Worker(core_fn, args(r, c), stack_size=STACK_SIZE[dtype]))
    flat_workers = [w for row in workers for w in row]

    # ---- runtime sequence ---------------------------------------------------------------
    total_words = (N * nb * fmt.block_bytes) // 4
    A_prods = [f.prod() for f in A_l3l2]
    B_prods = [f.prod() for f in B_l3l2]
    C_conses = [f.cons() for f in C_l2l3]

    if fmt.flat:
        w = fmt.block_bytes // 4

        def sequence(a, b, cc, A_hs, B_hs, C_hs):
            # Single 4D-TAP per row-block (n_rb tasks instead of n_rb * n_strips):
            # collapses insts.bin from ~97 KB -> ~5.5 KB and eliminates inter-strip DMA bubbles.
            for rb, tg in TaskGroup.pipelined(n_rb, depth=2):
                for col in range(cols):
                    c_tap = TensorAccessPattern(
                        (M, N), (rb * rows * m) * N + col * n_core,
                        [n_strips, rows * m, n_core],
                        [cols * n_core, N, 1])
                    C_hs[col].drain(cc, tap=c_tap, wait=True, group=tg)
                    if col < n_shim_a:
                        row0 = (rb * rows + col) * m
                        a_tap = TensorAccessPattern(
                            (M, K), row0 * K,
                            [n_strips, K // k, m, k],
                            [0, k, K, 1])
                        A_hs[col].fill(a, tap=a_tap, group=tg)
                    b_tap = TensorAccessPattern(
                        (total_words,), col * n_core * nb * w,
                        [n_strips, nb, n_core, w],
                        [cols * n_core * nb * w, w, nb * w, 1])
                    B_hs[col].fill(b, tap=b_tap, group=tg)
    else:
        def b_taps(g):
            n0 = g * n_core
            taps = []
            for kap in (0, 1):
                npairs = pairs[kap]
                if npairs == 0:
                    continue
                s_rho = (_q6_window_word(n0, 1, kap, nb) - _q6_window_word(n0, 0, kap, nb))
                base = _q6_window_word(n0, 0, kap, nb)
                taps.append(TensorAccessPattern(
                    (total_words,), base, [npairs, 2, nh, 53], [105, s_rho, 105 * nb, 1]))
            return taps

        def a_taps(rb, sc):
            row0 = (rb * rows + sc) * m
            taps = []
            for kap in (0, 1):
                if pairs[kap] == 0:
                    continue
                taps.append(TensorAccessPattern((M, K), row0 * K + kap * 256,
                                                [pairs[kap], 4, m, k], [512, 64, K, 1]))
            return taps

        steps = [(rb, st) for rb in range(n_rb) for st in range(n_strips)]

        def sequence(a, b, cc, A_hs, B_hs, C_hs):
            for si, tg in TaskGroup.pipelined(len(steps), depth=2):
                rb, s = steps[si]
                for col in range(cols):
                    g = s * cols + col
                    c_tap = TensorAccessPattern((M, N), (rb * rows * m) * N + g * n_core,
                                                [rows * m, n_core], [N, 1])
                    C_hs[col].drain(cc, tap=c_tap, wait=True, group=tg)
                    # Every A/B push occupies a shim MM2S task-queue slot (depth 4) until a
                    # completion token retires it. Unawaited fills never retire, so mlir-aie
                    # inserts v0.1 MASKPOLL queue-space waits, which amdxdna rejects ("Unsupported
                    # op 4"). Await the LAST fill of each channel per step: tokens retire in order,
                    # so that retires the whole step. With TaskGroup depth 2 at most
                    # 2 steps * 2 taps = 4 pushes are outstanding per channel.
                    if col < n_shim_a:
                        ats = a_taps(rb, col)
                        for ti, t in enumerate(ats):
                            A_hs[col].fill(a, tap=t, group=tg, wait=(ti == len(ats) - 1))
                    bts = b_taps(g)
                    for ti, t in enumerate(bts):
                        B_hs[col].fill(b, tap=t, group=tg, wait=(ti == len(bts) - 1))

    rt = Runtime(sequence, [A, B, C, A_prods, B_prods, C_conses])
    return Program(iron.get_current_device(), rt, workers=flat_workers).resolve_program()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="IRON K3a native-GGUF quantized GEMM generator (AIE2P npu2)")
    p.add_argument("--M", type=int, default=256)
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--dtype", default="q4_k", choices=["q4_k", "q5_k", "q6_k", "q8_0", "q4_0"])
    p.add_argument("--cols", type=int, default=8, choices=[4, 8])
    p.add_argument("--m-core", type=int, default=64, choices=[32, 64])
    p.add_argument("--n-core", type=int, default=None, help="q6_k: 16 (N_macro 128) or 32 (N_macro 256); others 32")
    p.add_argument("--fast-math", action="store_true", help="Use native AIE2P bfp16ebs8 for q4_k (~8.4e-5 NMSE, ~2x faster than exact BF16)")
    add_output_args(p)
    a = p.parse_args(argv)
    n_core = a.n_core or 32
    try:
        validate(a.dtype, a.M, a.N, a.K, a.cols, a.m_core, n_core)
    except ValueError as e:
        print(f"xgemm_q4k_q6k: {e}", file=sys.stderr)
        return 2
    kw = dict(dtype=a.dtype, M=a.M, N=a.N, K=a.K, cols=a.cols, m_core=a.m_core, n_core=n_core, fast_math=a.fast_math)
    if HAVE_IRON:
        fmt = FORMATS[a.dtype]
        bf16 = bf16_dtype()
        kw["A"] = np.ndarray[(a.M, a.K), np.dtype[bf16]]
        kw["B"] = np.ndarray[((a.N * (a.K // 256) * fmt.block_bytes) // 4,), np.dtype[np.int32]]
        kw["C"] = np.ndarray[(a.M, a.N), np.dtype[np.float32]]
    return run_cli(xgemm_quant if HAVE_IRON else None, kw, a,
                   describe(a.dtype, a.M, a.N, a.K, a.cols, a.m_core, n_core, a.fast_math))


if __name__ == "__main__":
    raise SystemExit(main())
