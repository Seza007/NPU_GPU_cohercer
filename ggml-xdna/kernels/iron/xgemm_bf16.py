#!/usr/bin/env python3
"""IRON K1/K1.5 whole-array BF16 GEMM generator (AIE2P `npu2`, mlir-aie >= 1.4).

    C[M, N] (FP32) = A[M, K] (BF16, row-major) * B[N, K]^T (BF16, GGML native layout)

Geometry (R-5): 4 compute rows x `cols` columns.
  * core (row r, col c) owns the output tile C[m0 + r*m_core : +m_core, n0 + c*n_core : +n_core]
  * A: Shim -> MemTile (split by row) -> broadcast to every column of row r
  * B: Shim -> MemTile (forward) -> broadcast to the 4 rows of column c
  * C: core -> MemTile (join over rows) -> Shim S2MM
  * M_macro = 4 * m_core (256 for XGEMM-L m_core=64, 128 for XGEMM-S m_core=32)
  * N_macro = cols * n_core (256 on 8 columns)
  * K is streamed (k_core = 64 per object), so any K % 64 == 0 works in one dispatch.

`--accumulate-c`: K1.5 outer-chunk support (K > 4096 APR chunks). The core initialises its FP32 C
tile from the previous chunk's partial C (`C_in`) instead of zeroing. A compute tile has only TWO
S2MM DMA channels (A and B already use both), so C_in cannot be a third input fifo (aiecc refuses:
"no tile has spare DMA capacity"). Instead the variant ships A and C_in through ONE per-core fifo
(per output tile: object 0 = C_in tile [m,n] f32, then k_iters A tiles [m,k] bf16 - both 8 KB for
m_core=64) and drops the horizontal A broadcast (each column re-reads A from DDR; fine for the rare
K>4096 fallback). The plain variant needs none of this: K is streamed, so any K fits one dispatch.

`--cols 4` guard: a 4-column partition owns 4 MemTiles (2 MiB), so M_macro must be
<= 128 (m_core = 32) or the APR panel overflows MemTile SRAM (review 2.3 #3).

L1 budget per core (m_core=64, double-buffered): A 16 KB + B 8 KB + C 16 KB = 40 KB.
"""

import argparse
import sys

from _iron_common import (  # noqa: E402
    AIE2P_L1_BYTES,
    HAVE_IRON,
    NPU2_ROWS,
    add_output_args,
    bf16_dtype,
    kobj,
    run_cli,
)

K_CORE = 64
N_CORE = 32
MAX_M_MACRO_4COL = 128

if HAVE_IRON:
    import aie.iron as iron
    import numpy as np
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import Kernel


def l1_footprint_bytes(m_core, accumulate_c=False):
    a = 2 * m_core * K_CORE * 2
    b = 2 * N_CORE * K_CORE * 2
    c = 2 * m_core * N_CORE * 4
    cin = 0  # C_in rides in the A fifo (same 8 KB object size), no extra buffers
    return a + b + c + cin


def validate(M, N, K, cols, m_core, accumulate_c):
    if cols not in (4, 8):
        raise ValueError(f"cols must be 4 or 8, got {cols}")
    if m_core not in (32, 64):
        raise ValueError(f"m_core must be 32 (XGEMM-S) or 64 (XGEMM-L), got {m_core}")
    m_macro = NPU2_ROWS * m_core
    if cols == 4 and m_macro > MAX_M_MACRO_4COL:
        raise ValueError(
            f"4-column partition: M_macro={m_macro} > {MAX_M_MACRO_4COL} overflows the 2 MiB MemTile SRAM "
            f"(4 MemTiles); use m_core=32 (M_macro=128) or k_chunk=2048"
        )
    n_macro = cols * N_CORE
    if M <= 0 or M % m_macro:
        raise ValueError(f"M={M} must be a positive multiple of M_macro={m_macro}")
    if N <= 0 or N % n_macro:
        raise ValueError(f"N={N} must be a positive multiple of N_macro={n_macro}")
    if K <= 0 or K % K_CORE:
        raise ValueError(f"K={K} must be a positive multiple of {K_CORE}")
    fp = l1_footprint_bytes(m_core, accumulate_c)
    if fp > AIE2P_L1_BYTES - 12 * 1024:
        raise ValueError(f"L1 footprint {fp} B exceeds the 52 KB budget (64 KB minus stack/locks)")


def describe(M, N, K, cols, m_core, accumulate_c, fast_math=False):
    return {
        "device": "npu2", "M": M, "N": N, "K": K, "cols": cols, "rows": NPU2_ROWS,
        "m_core": m_core, "k_core": K_CORE, "n_core": N_CORE,
        "M_macro": NPU2_ROWS * m_core, "N_macro": cols * N_CORE,
        "k_iters_per_tile": K // K_CORE, "accumulate_c": accumulate_c,
        "fast_math": fast_math,
        "l1_footprint_bytes": l1_footprint_bytes(m_core, accumulate_c), "l1_capacity_bytes": AIE2P_L1_BYTES,
        "kernel_abi": "MLIR_AIE(opcode=3, instr, n_words, A bf16[M,K], B bf16[N,K], C f32[M,N]" + (", Cin f32[M,N])" if accumulate_c else ")"),
    }


if HAVE_IRON:

    @iron.jit
    def xgemm_bf16(
        A: In, B: In, C: Out, *,
        M: CompileTime[int], N: CompileTime[int], K: CompileTime[int],
        cols: CompileTime[int], m_core: CompileTime[int],
        fast_math: CompileTime[bool] = False,
    ):
        return _design(A, B, C, M, N, K, cols, m_core, None, fast_math)

    @iron.jit
    def xgemm_bf16_acc(
        A: In, B: In, Cin: In, C: Out, *,
        M: CompileTime[int], N: CompileTime[int], K: CompileTime[int],
        cols: CompileTime[int], m_core: CompileTime[int],
    ):
        return _design(A, B, C, M, N, K, cols, m_core, Cin, False)


def _design(A, B, C, M, N, K, cols, m_core, Cin, fast_math=False):
    bf16 = bf16_dtype()
    m, k, n = m_core, K_CORE, N_CORE
    rows = NPU2_ROWS
    depth = 2
    acc = Cin is not None
    n_shim_a = min(rows, cols)
    n_a_per_shim = max(1, rows // cols)
    n_tiles = (M // m) * (N // n) // (rows * cols)   # output tiles per core
    k_iters = K // k

    A_l1 = np.ndarray[(m, k), np.dtype[bf16]]
    B_l1 = np.ndarray[(n, k), np.dtype[bf16]]
    C_l1 = np.ndarray[(m, n), np.dtype[np.float32]]
    A_l2 = np.ndarray[(m * k * n_a_per_shim,), np.dtype[bf16]]
    B_l2 = np.ndarray[(n * k,), np.dtype[bf16]]
    C_l2 = np.ndarray[(m * n * rows,), np.dtype[np.float32]]

    suffix = "64x64x32" if m == 64 else "32x64x32"
    zero_name = "zero_f32_64x32" if m == 64 else "zero_f32_32x32"
    obj = kobj("mm_bf16.o")
    if acc:
        assert m * k * 2 == m * n * 4, "A tile and C_in tile must have equal byte size (m_core*64*2 == m_core*32*4)"
        AC_l1 = np.ndarray[(m * k * 2,), np.dtype[np.uint8]]
        AC_l2 = np.ndarray[(m * k * 2 * rows,), np.dtype[np.uint8]]
        mm = Kernel(f"xgemm_bf16_core_{suffix}_acc", obj, [AC_l1, B_l1, C_l1, AC_l1, np.int32, np.int32])
        a_tile_tap = b_tile_tap = c_tile_tap = None
    else:
        zero = Kernel(zero_name, obj, [C_l1])
        kern_stem = "xgemm_bfp16_tiled" if fast_math else "xgemm_bf16_tiled"
        mm = Kernel(f"{kern_stem}_{suffix}", obj, [A_l1, B_l1, C_l1])
        # Hardware MemTile 4D-DMA tiling (0 core cycles for tile packing/unpacking):
        #   exact BF16 mmul<4,8,8>: A (4x8), B (8x8), C (4x8)
        #   native BFP16 mac_8x8_8x8T_conf: A (8x8), B (8x8), C (8x8)
        a_tile_tap = TensorAccessPattern.full((m, k)).tile((8, 8) if fast_math else (4, 8))
        b_tile_tap = TensorAccessPattern.full((n, k)).tile((8, 8))
        c_tile_tap = TensorAccessPattern.full((m, n)).tile((8, 8) if fast_math else (4, 8))

    # ---- fifos ------------------------------------------------------------
    B_l3l2, B_l2l1, C_l2l3 = [], [], []
    C_l1l2 = [[] for _ in range(rows)]
    if acc:
        AC_l3l2, AC_l2l1 = [], []
    else:
        A_l3l2, A_l2l1 = [], []
        for i in range(n_shim_a):
            f = ObjectFifo(A_l2, name=f"A_L3L2_{i}", depth=depth)
            A_l3l2.append(f)
            A_l2l1.extend(f.cons().split(
                [m * k * j for j in range(n_a_per_shim)],
                obj_types=[A_l1] * n_a_per_shim,
                names=[f"A_L2L1_{i * n_a_per_shim + j}" for j in range(n_a_per_shim)],
                to_stream=[a_tile_tap] * n_a_per_shim,
            ))
    for c in range(cols):
        bf = ObjectFifo(B_l2, name=f"B_L3L2_{c}", depth=depth)
        B_l3l2.append(bf)
        B_l2l1.append(bf.cons().forward(obj_type=B_l1, name=f"B_L2L1_{c}", to_stream=b_tile_tap))
        cf = ObjectFifo(C_l2, name=f"C_L2L3_{c}", depth=depth)
        C_l2l3.append(cf)
        tmp = cf.prod().join(
            [m * n * r for r in range(rows)], obj_types=[C_l1] * rows,
            names=[f"C_L1L2_{c}_{r}" for r in range(rows)], depths=[depth] * rows,
            from_stream=[c_tile_tap] * rows if c_tile_tap is not None else None,
        )
        for r in range(rows):
            C_l1l2[r].append(tmp[r])
        if acc:
            acf = ObjectFifo(AC_l2, name=f"AC_L3L2_{c}", depth=depth)
            AC_l3l2.append(acf)
            AC_l2l1.append(acf.cons().split([m * k * 2 * r for r in range(rows)], obj_types=[AC_l1] * rows,
                                            names=[f"AC_L2L1_{c}_{r}" for r in range(rows)]))

    # ---- core program -------------------------------------------------------
    if acc:
        def core_fn(in_ac, in_b, out_c, mmk):
            for _ in range_(n_tiles):
                ec = out_c.acquire(1)
                two = in_ac.acquire(2)                # object 0 of each tile: C_in, object 1: first A
                ci = two[0]
                ea = two[1]
                eb = in_b.acquire(1)
                mmk(ea, eb, ec, ci, 1, 1)             # first K step: C = C_in + A*B^T
                in_ac.release(2)                      # releases C_in and A
                in_b.release(1)
                for _ in range_(k_iters - 1):
                    ea = in_ac.acquire(1)
                    eb = in_b.acquire(1)
                    mmk(ea, eb, ec, ea, 1, 0)         # C_in operand unused when first_k = 0
                    in_ac.release(1)
                    in_b.release(1)
                out_c.release(1)
        workers = Worker.grid(
            rows, cols,
            lambda r, c: Worker(core_fn, [AC_l2l1[c][r].cons(), B_l2l1[c].cons(), C_l1l2[r][c].prod(), mm],
                                stack_size=0xD00))
    else:
        def core_fn(in_a, in_b, out_c, zk, mmk):
            for _ in range_(n_tiles):
                ec = out_c.acquire(1)
                zk(ec)
                for _ in range_(k_iters):
                    ea = in_a.acquire(1)
                    eb = in_b.acquire(1)
                    mmk(ea, eb, ec)
                    in_a.release(1)
                    in_b.release(1)
                out_c.release(1)
        workers = Worker.grid(
            rows, cols,
            lambda r, c: Worker(core_fn, [A_l2l1[r].cons(), B_l2l1[c].cons(), C_l1l2[r][c].prod(),
                                         zero, mm], stack_size=0xD00))
    flat = [w for row in workers for w in row]

    # ---- runtime sequence ---------------------------------------------------
    n_strips = N // (n * cols)
    B_prods = [f.prod() for f in B_l3l2]
    C_conses = [f.cons() for f in C_l2l3]

    if acc:
        AC_prods = [f.prod() for f in AC_l3l2]

        def sequence(a, b, cin, cc, AC_hs, B_hs, C_hs):
            # Reinterpret-free: A and C_in are two typed host buffers; each fill feeds the same fifo.
            for rb, tg in TaskGroup.pipelined(M // m // rows, depth=2):
                for s in range(n_strips):
                    for col in range(cols):
                        g = s * cols + col
                        c_tap = TensorAccessPattern((M, N), (rb * rows * m) * N + g * n, [rows * m, n], [N, 1])
                        C_hs[col].drain(cc, tap=c_tap, wait=True, group=tg)
                        AC_hs[col].fill(cin, tap=c_tap, group=tg)
                        AC_hs[col].fill(a, tap=TensorAccessPattern((M, K), rb * rows * m * K, [K // k, rows * m, k], [k, K, 1]),
                                        group=tg)
                        B_hs[col].fill(b, tap=TensorAccessPattern((N, K), g * n * K, [K // k, n, k], [k, K, 1]), group=tg)

        rt = Runtime(sequence, [A, B, Cin, C, AC_prods, B_prods, C_conses])
    else:
        A_tiles = (TensorAccessPattern.full((M, K)).tile((m * n_a_per_shim, k))
                   .repeat(N // n // cols).permute((1, 0, 2, 3, 4)))
        B_tiles = TensorAccessPattern.full((N, K)).tile((n, k))
        C_tiles = TensorAccessPattern.full((M, N)).tile((m * rows, n))
        A_prods = [f.prod() for f in A_l3l2]

        def sequence(a, b, cc, A_hs, B_hs, C_hs):
            for row, tg in TaskGroup.pipelined(M // m // rows, depth=4):
                for col in range(cols):
                    C_hs[col].drain(cc, tap=C_tiles[row, col::cols], wait=True, group=tg)
                    if col < n_shim_a:
                        A_hs[col].fill(a, tap=A_tiles[row * n_shim_a + col], group=tg)
                    B_hs[col].fill(b, tap=B_tiles[col::cols], group=tg)

        rt = Runtime(sequence, [A, B, C, A_prods, B_prods, C_conses])
    return Program(iron.get_current_device(), rt, workers=flat).resolve_program()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="IRON K1/K1.5 BF16 GEMM generator (AIE2P npu2)")
    p.add_argument("--M", type=int, default=256)
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--K", type=int, default=256)
    p.add_argument("--dtype", default="bf16", choices=["bf16", "f16"], help="f16 weights are widened to BF16 by the host stager")
    p.add_argument("--cols", type=int, default=8, choices=[4, 8])
    p.add_argument("--m-core", type=int, default=64, choices=[32, 64])
    p.add_argument("--accumulate-c", action="store_true", help="K1.5: init C from a partial FP32 C_in (K>4096 outer chunks)")
    p.add_argument("--fast-math", action="store_true", help="Use native AIE2P bfp16ebs8 (512 MACs/cycle, ~2.4e-4 NMSE, 1.8x faster than exact BF16)")
    add_output_args(p)
    a = p.parse_args(argv)
    try:
        validate(a.M, a.N, a.K, a.cols, a.m_core, a.accumulate_c)
    except ValueError as e:
        print(f"xgemm_bf16: {e}", file=sys.stderr)
        return 2
    kw = dict(M=a.M, N=a.N, K=a.K, cols=a.cols, m_core=a.m_core)
    if not a.accumulate_c:
        kw["fast_math"] = a.fast_math
    if HAVE_IRON:
        bf16 = bf16_dtype()
        kw["A"] = np.ndarray[(a.M, a.K), np.dtype[bf16]]
        kw["B"] = np.ndarray[(a.N, a.K), np.dtype[bf16]]
        kw["C"] = np.ndarray[(a.M, a.N), np.dtype[np.float32]]
        if a.accumulate_c:
            kw["Cin"] = np.ndarray[(a.M, a.N), np.dtype[np.float32]]
    fn = xgemm_bf16_acc if (HAVE_IRON and a.accumulate_c) else (xgemm_bf16 if HAVE_IRON else None)
    return run_cli(fn, kw, a, describe(a.M, a.N, a.K, a.cols, a.m_core, a.accumulate_c, a.fast_math))


if __name__ == "__main__":
    raise SystemExit(main())
