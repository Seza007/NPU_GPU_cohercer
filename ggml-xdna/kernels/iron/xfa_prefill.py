#!/usr/bin/env python3
"""IRON K4 Flash-Attention prefill generator (AIE2P `npu2`, mlir-aie >= 1.4).

    Out[Lq, D] (FP32) = softmax(scale * Q K^T + causal/kv_len mask) V      (one attention head)

  Q  [Lq, D]            bf16, row-major (host stages / RNE-converts activations)
  KV [Lk/32, 2, 32, D]  bf16, K tile then V tile per 32 keys (interleaved by the host KV staging ring)
  Out[Lq, D]            f32

Core (col c, row r) owns one 16-row Q tile per Q block: global q rows
  qb * (cols*64) + c*64 + r*16 .. +16.
Every column reads the (small) KV stream independently from DDR; the 4 cores of a column share it via a
MemTile broadcast. Online-softmax state lives in the core's L1 (kernels/aie2p/fa_prefill.cc).

L1 per core (D=128): Q 4 KB + KV 2 x 16 KB + O acc 8 KB + out 2 x 8 KB(stage) ~ 60 KB -> D=128 uses
single-buffered Out; D=64 uses double-buffered. aiecc verifies the allocation.
"""

import argparse
import math
import sys

from _iron_common import AIE2P_L1_BYTES, HAVE_IRON, NPU2_ROWS, add_output_args, bf16_dtype, kobj, run_cli

BQ = 16
BK = 32

if HAVE_IRON:
    import aie.iron as iron
    import numpy as np
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.kernel import Kernel


def l1_footprint_bytes(D):
    return BQ * D * 2 + 2 * (2 * BK * D * 2) + BQ * D * 4 + BQ * D * 4 + BQ * BK * 6 + 2048


def validate(D, Lq, Lk, cols):
    if D not in (64, 128):
        raise ValueError("D must be 64 or 128")
    if cols not in (4, 8):
        raise ValueError("cols must be 4 or 8")
    q_blk = cols * NPU2_ROWS * BQ
    if Lq <= 0 or Lq % q_blk:
        raise ValueError(f"Lq={Lq} must be a positive multiple of {q_blk} (= cols*4*{BQ})")
    if Lk <= 0 or Lk % BK:
        raise ValueError(f"Lk={Lk} must be a positive multiple of {BK}")
    fp = l1_footprint_bytes(D)
    if fp > AIE2P_L1_BYTES - 4096:
        raise ValueError(f"L1 footprint {fp} B too large")


def describe(D, Lq, Lk, cols, causal):
    return {"device": "npu2", "D": D, "Lq": Lq, "Lk": Lk, "cols": cols, "BQ": BQ, "BK": BK, "causal": causal,
            "q_blocks": Lq // (cols * NPU2_ROWS * BQ), "kv_tiles": Lk // BK,
            "l1_footprint_bytes": l1_footprint_bytes(D),
            "kernel_abi": "MLIR_AIE(opcode=3, instr, n_words, Q bf16[Lq,D], KV bf16[Lk/32,2,32,D], Out f32[Lq,D])"}


if HAVE_IRON:

    @iron.jit
    def xfa_prefill(
        Q: In, KV: In, O: Out, *,
        D: CompileTime[int], Lq: CompileTime[int], Lk: CompileTime[int], cols: CompileTime[int],
        causal: CompileTime[int],
    ):
        return _design(Q, KV, O, D, Lq, Lk, cols, causal)


def _design(Q, KV, O, D, Lq, Lk, cols, causal):
    bf16 = bf16_dtype()
    rows = NPU2_ROWS
    n_qb = Lq // (cols * rows * BQ)
    n_kv = Lk // BK
    scale_log2e = float(math.log2(math.e) / math.sqrt(D))
    out_depth = 1 if D == 128 else 2

    Q_l1 = np.ndarray[(BQ, D), np.dtype[bf16]]
    Q_l2 = np.ndarray[(rows * BQ * D,), np.dtype[bf16]]
    KV_obj = np.ndarray[(2 * BK * D,), np.dtype[bf16]]
    O_l1 = np.ndarray[(BQ, D), np.dtype[np.float32]]
    O_l2 = np.ndarray[(rows * BQ * D,), np.dtype[np.float32]]

    obj = kobj("fa_prefill.o")
    init_k = Kernel(f"fa_init_obj_d{D}", obj, [])
    kv_k = Kernel(f"fa_kv_obj_d{D}", obj, [Q_l1, KV_obj, np.float32, np.int32, np.int32, np.int32, np.int32])
    fin_k = Kernel(f"fa_finalize_obj_d{D}", obj, [O_l1, np.int32])

    q_l3l2, q_l2l1, kv_fifos, o_l2l3 = [], [], [], []
    o_l1l2 = [[None] * cols for _ in range(rows)]
    for c in range(cols):
        qf = ObjectFifo(Q_l2, name=f"Q_L3L2_{c}", depth=1)
        q_l3l2.append(qf)
        q_l2l1.append(qf.cons().split([BQ * D * r for r in range(rows)], obj_types=[Q_l1] * rows,
                                      names=[f"Q_L2L1_{c}_{r}" for r in range(rows)], depths=[1] * rows))
        kv_fifos.append(ObjectFifo(KV_obj, name=f"KV_{c}", depth=2))
        of = ObjectFifo(O_l2, name=f"O_L2L3_{c}", depth=1)
        o_l2l3.append(of)
        tmp = of.prod().join([BQ * D * r for r in range(rows)], obj_types=[O_l1] * rows,
                             names=[f"O_L1L2_{c}_{r}" for r in range(rows)], depths=[out_depth] * rows)
        for r in range(rows):
            o_l1l2[r][c] = tmp[r]

    def core_fn(in_q, in_kv, out_o, init, kv, fin, q_off, q_stride):
        for _ in range_(n_qb):
            eq = in_q.acquire(1)
            init()
            for _ in range_(n_kv):
                ekv = in_kv.acquire(1)
                kv(eq, ekv, scale_log2e, q_off, q_stride, Lk, causal)
                in_kv.release(1)
            eo = out_o.acquire(1)
            fin(eo, n_qb)
            out_o.release(1)
            in_q.release(1)

    workers = Worker.grid(
        rows, cols,
        lambda r, c: Worker(core_fn, [q_l2l1[c][r].cons(), kv_fifos[c].cons(), o_l1l2[r][c].prod(),
                                      init_k, kv_k, fin_k, c * rows * BQ + r * BQ, cols * rows * BQ],
                            stack_size=0x1400))
    flat = [w for row in workers for w in row]

    q_prods = [f.prod() for f in q_l3l2]
    kv_prods = [f.prod() for f in kv_fifos]
    o_conses = [f.cons() for f in o_l2l3]

    def sequence(q, kv, o, Q_hs, KV_hs, O_hs):
        for qb, tg in TaskGroup.pipelined(n_qb, depth=2):
            for c in range(cols):
                row0 = qb * cols * rows * BQ + c * rows * BQ
                O_hs[c].drain(o, tap=TensorAccessPattern((Lq, D), row0 * D, [rows * BQ, D], [D, 1]),
                              wait=True, group=tg)
                Q_hs[c].fill(q, tap=TensorAccessPattern((Lq, D), row0 * D, [rows * BQ, D], [D, 1]), group=tg)
                KV_hs[c].fill(kv, tap=TensorAccessPattern((n_kv * 2 * BK * D,), 0, [n_kv, 2 * BK * D], [2 * BK * D, 1]),
                              group=tg)

    rt = Runtime(sequence, [Q, KV, O, q_prods, kv_prods, o_conses])
    return Program(iron.get_current_device(), rt, workers=flat).resolve_program()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="IRON K4 flash-attention prefill generator (AIE2P npu2)")
    p.add_argument("--D", type=int, default=128)
    p.add_argument("--Lq", type=int, default=None, help="default: one Q block (cols*64)")
    p.add_argument("--Lk", type=int, default=256)
    p.add_argument("--cols", type=int, default=8, choices=[4, 8])
    p.add_argument("--causal", type=int, default=1, choices=[0, 1])
    add_output_args(p)
    a = p.parse_args(argv)
    Lq = a.Lq or a.cols * NPU2_ROWS * BQ
    try:
        validate(a.D, Lq, a.Lk, a.cols)
    except ValueError as e:
        print(f"xfa_prefill: {e}", file=sys.stderr)
        return 2
    kw = dict(D=a.D, Lq=Lq, Lk=a.Lk, cols=a.cols, causal=a.causal)
    if HAVE_IRON:
        bf16 = bf16_dtype()
        kw["Q"] = np.ndarray[(Lq, a.D), np.dtype[bf16]]
        kw["KV"] = np.ndarray[((a.Lk // BK) * 2 * BK * a.D,), np.dtype[bf16]]
        kw["O"] = np.ndarray[(Lq, a.D), np.dtype[np.float32]]
    return run_cli(xfa_prefill if HAVE_IRON else None, kw, a, describe(a.D, Lq, a.Lk, a.cols, a.causal))


if __name__ == "__main__":
    raise SystemExit(main())
