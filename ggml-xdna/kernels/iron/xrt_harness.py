#!/usr/bin/env python3
"""Tiny pyxrt harness for ggml-xdna AIE2P xclbins (real silicon, XRT 2.21.75).

Needs `pyxrt` (Arch `xrt` package installs it at /usr/lib/python3.14/site-packages)
and numpy (ironenv). Run via kernels/compile_kernels.sh --hw-test, or:

    PYTHONPATH=/usr/lib/python3.14/site-packages \
      ~/.local/share/ggml-xdna/ironenv/bin/python kernels/iron/xrt_harness.py \
      dma --xclbin X --insts Y --bytes 16777216

Sub-commands:
  load    register xclbin + create hw_context + open kernel (G-ENV)
  dma     loopback/passthrough probe: verify out==in, report latency + GB/s (G-LAT / G-BW)
  gemm    run a BF16 xgemm xclbin and compare against an FP64 reference
  qgemm   run a native-GGUF xgemm_q4k / xgemm_q6k xclbin vs FP64 dequant reference
"""

import argparse
import statistics
import sys
import time

import numpy as np

try:
    import pyxrt
except ImportError:  # pragma: no cover
    sys.path.insert(0, "/usr/lib/python3.14/site-packages")
    import pyxrt  # noqa: E402

SYNC_TO = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE
SYNC_FROM = pyxrt.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE


class Kernel:
    def __init__(self, xclbin_path, insts_path, name="MLIR_AIE"):
        t0 = time.perf_counter()
        self.dev = pyxrt.device(0)
        self.xclbin = pyxrt.xclbin(xclbin_path)
        self.dev.register_xclbin(self.xclbin)
        uuid = self.xclbin.get_uuid()
        self.ctx = pyxrt.hw_context(self.dev, uuid)
        kernels = [k.get_name() for k in self.xclbin.get_kernels()]
        if name not in kernels:
            name = kernels[0]
        self.name = name
        self.kernel = pyxrt.kernel(self.ctx, name)
        self.load_ms = (time.perf_counter() - t0) * 1e3
        insts = np.fromfile(insts_path, dtype=np.uint32)
        self.n_insts = insts.size
        self.bo_instr = pyxrt.bo(self.dev, insts.nbytes, pyxrt.bo.cacheable, self.kernel.group_id(1))
        np.frombuffer(self.bo_instr.map(), dtype=np.uint32)[:] = insts
        self.bo_instr.sync(SYNC_TO)

    def bo(self, nbytes, argno):
        return pyxrt.bo(self.dev, nbytes, pyxrt.bo.host_only, self.kernel.group_id(argno))

    def run(self, *bos):
        """Dispatch with a reused pyxrt.run (args: opcode=3, instr BO, n_words, bufs...). Returns ert state."""
        if getattr(self, "_run", None) is None or self._bos != bos:
            self._run = pyxrt.run(self.kernel)
            self._run.set_arg(0, 3)
            self._run.set_arg(1, self.bo_instr)
            self._run.set_arg(2, self.n_insts)
            for i, b in enumerate(bos):
                self._run.set_arg(3 + i, b)
            self._bos = bos
        self._run.start()
        st = self._run.wait()
        if st != pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            raise RuntimeError(f"kernel run ended in state {st}")
        return st


def view(bo, dtype, count=None):
    arr = np.frombuffer(bo.map(), dtype=dtype)
    return arr if count is None else arr[:count]


def cmd_load(a):
    k = Kernel(a.xclbin, a.insts)
    print(f"[G-ENV] OK kernel={k.name} insts_words={k.n_insts} register+ctx+open={k.load_ms:.2f} ms")
    return 0


def cmd_dma(a):
    k = Kernel(a.xclbin, a.insts)
    n = a.bytes
    bi, bo_ = k.bo(n, 3), k.bo(n, 4)
    rng = np.random.default_rng(1)
    src = rng.integers(0, 2**32, size=n // 4, dtype=np.uint32)
    view(bi, np.uint32)[:] = src
    view(bo_, np.uint32)[:] = 0
    bi.sync(SYNC_TO)
    bo_.sync(SYNC_TO)
    ts = []
    for i in range(a.warmup + a.iters):
        t0 = time.perf_counter()
        k.run(bi, bo_)
        t1 = time.perf_counter()
        if i >= a.warmup:
            ts.append((t1 - t0) * 1e6)
    bo_.sync(SYNC_FROM)
    ok = bool(np.array_equal(view(bo_, np.uint32), src)) if not a.no_verify else None
    ts.sort()
    p50 = statistics.median(ts)
    gbs_in = n / (p50 * 1e-6) / 1e9
    print(
        f"[dma] bytes={n} iters={a.iters} lat_us min={ts[0]:.1f} p50={p50:.1f} p99={ts[int(0.99 * (len(ts) - 1))]:.1f} "
        f"| read GB/s(p50)={gbs_in:.2f} write GB/s={gbs_in:.2f} total r+w GB/s={2 * gbs_in:.2f} verified={ok}"
    )
    return 0 if ok in (True, None) else 1


def bf16_round(x):
    """FP32 -> BF16 RNE, returned as float32 holding the BF16 value."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    r = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return r.astype(np.uint32).view(np.float32)


def to_bf16_bits(x):
    x = np.ascontiguousarray(x, dtype=np.float32)
    u = x.view(np.uint32).astype(np.uint64)
    return (((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF).astype(np.uint16)


def nmse(got, ref):
    got = got.astype(np.float64)
    ref = ref.astype(np.float64)
    return float(np.sum((got - ref) ** 2) / max(np.sum(ref**2), 1e-300))


def cmd_gemm(a):
    k = Kernel(a.xclbin, a.insts)
    M, N, K = a.M, a.N, a.K
    rng = np.random.default_rng(7)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((N, K)).astype(np.float32)  # GGML layout [N, K]
    Ab, Bb = to_bf16_bits(A), to_bf16_bits(B)
    ba, bb, bc = k.bo(Ab.nbytes, 3), k.bo(Bb.nbytes, 4), k.bo(M * N * 4, 5)
    view(ba, np.uint16)[:] = Ab.ravel()
    view(bb, np.uint16)[:] = Bb.ravel()
    view(bc, np.float32)[:] = 0
    for b in (ba, bb, bc):
        b.sync(SYNC_TO)
    ts = []
    for i in range(a.warmup + a.iters):
        t0 = time.perf_counter()
        st = k.run(ba, bb, bc)
        t1 = time.perf_counter()
        if i >= a.warmup:
            ts.append((t1 - t0) * 1e6)
    bc.sync(SYNC_FROM)
    C = view(bc, np.float32).reshape(M, N).copy()
    ref = bf16_round(A).astype(np.float64) @ bf16_round(B).astype(np.float64).T
    e = nmse(C, ref)
    p50 = statistics.median(ts)
    tflops = 2.0 * M * N * K / (p50 * 1e-6) / 1e12
    print(f"[gemm] M={M} N={N} K={K} state={st} NMSE={e:.3e} p50_us={p50:.1f} TFLOPS={tflops:.3f} max_abs_err={np.max(np.abs(C - ref)):.3e}")
    return 0 if e <= a.nmse_max else 1


# ---------------------------------------------------------------------------------------------
# Native GGUF block generators + FP64 dequant references (llama.cpp ggml-quants.c semantics)
# ---------------------------------------------------------------------------------------------
BLOCK_BYTES = {"q4_k": 144, "q5_k": 176, "q6_k": 210}


def random_blocks(dtype, n_rows, nb, seed=3):
    """Random but VALID native GGUF blocks, shape [n_rows, nb, block_bytes] uint8."""
    rng = np.random.default_rng(seed)
    bb = BLOCK_BYTES[dtype]
    blk = rng.integers(0, 256, size=(n_rows, nb, bb), dtype=np.uint8)
    def f16(shape, lo, hi):
        return rng.uniform(lo, hi, size=shape).astype(np.float16).view(np.uint8).reshape(*shape, 2)
    if dtype in ("q4_k", "q5_k"):
        blk[..., 0:2] = f16((n_rows, nb), 0.002, 0.02)
        blk[..., 2:4] = f16((n_rows, nb), 0.001, 0.01)
    else:
        blk[..., 208:210] = f16((n_rows, nb), 0.002, 0.02)
    return blk


def _scale_min_k4(s, j):
    if j < 4:
        return (s[..., j] & 63).astype(np.float64), (s[..., j + 4] & 63).astype(np.float64)
    sc = (s[..., j + 4] & 0x0F) | ((s[..., j - 4] >> 6) << 4)
    mn = (s[..., j + 4] >> 4) | ((s[..., j] >> 6) << 4)
    return sc.astype(np.float64), mn.astype(np.float64)


def dequant_ref(dtype, blk):
    """FP64 reference dequant -> [n_rows, nb*256] float64."""
    n_rows, nb, _ = blk.shape
    out = np.zeros((n_rows, nb, 256), dtype=np.float64)
    if dtype in ("q4_k", "q5_k"):
        d = blk[..., 0:2].copy().view(np.float16)[..., 0].astype(np.float64)
        dmin = blk[..., 2:4].copy().view(np.float16)[..., 0].astype(np.float64)
        sc12 = blk[..., 4:16]
        qh = blk[..., 16:48] if dtype == "q5_k" else None
        qs = blk[..., 48:176] if dtype == "q5_k" else blk[..., 16:144]
        for j in range(4):
            sc1, m1 = _scale_min_k4(sc12, 2 * j)
            sc2, m2 = _scale_min_k4(sc12, 2 * j + 1)
            q = qs[..., 32 * j:32 * j + 32]
            lo = (q & 0x0F).astype(np.float64)
            hi = (q >> 4).astype(np.float64)
            if qh is not None:
                lo = lo + 16.0 * ((qh & (1 << (2 * j))) != 0)
                hi = hi + 16.0 * ((qh & (2 << (2 * j))) != 0)
            out[..., 64 * j:64 * j + 32] = (d * sc1)[..., None] * lo - (dmin * m1)[..., None]
            out[..., 64 * j + 32:64 * j + 64] = (d * sc2)[..., None] * hi - (dmin * m2)[..., None]
    elif dtype == "q6_k":
        ql, qh = blk[..., 0:128], blk[..., 128:192]
        sc = blk[..., 192:208].copy().view(np.int8).astype(np.float64)
        d = blk[..., 208:210].copy().view(np.float16)[..., 0].astype(np.float64)
        for h in range(2):
            qlh, qhh, sch = ql[..., 64 * h:64 * h + 64], qh[..., 32 * h:32 * h + 32], sc[..., 8 * h:8 * h + 8]
            for l in range(32):
                isx = l // 16
                a = qlh[..., l]; b = qlh[..., l + 32]; c = qhh[..., l]
                q1 = ((a & 0xF) | (((c >> 0) & 3) << 4)).astype(np.float64) - 32
                q2 = ((b & 0xF) | (((c >> 2) & 3) << 4)).astype(np.float64) - 32
                q3 = ((a >> 4) | (((c >> 4) & 3) << 4)).astype(np.float64) - 32
                q4 = ((b >> 4) | (((c >> 6) & 3) << 4)).astype(np.float64) - 32
                out[..., 128 * h + 0 + l] = d * sch[..., isx + 0] * q1
                out[..., 128 * h + 32 + l] = d * sch[..., isx + 2] * q2
                out[..., 128 * h + 64 + l] = d * sch[..., isx + 4] * q3
                out[..., 128 * h + 96 + l] = d * sch[..., isx + 6] * q4
    return out.reshape(n_rows, nb * 256)


def cmd_qgemm(a):
    k = Kernel(a.xclbin, a.insts)
    M, N, K, dt = a.M, a.N, a.K, a.dtype
    nb = K // 256
    rng = np.random.default_rng(11)
    A = rng.standard_normal((M, K)).astype(np.float32)
    blk = random_blocks(dt, N, nb)
    Bbytes = blk.reshape(-1)
    W = dequant_ref(dt, blk)
    Ab = to_bf16_bits(A)
    ba, bb, bc = k.bo(Ab.nbytes, 3), k.bo(Bbytes.nbytes, 4), k.bo(M * N * 4, 5)
    view(ba, np.uint16)[:] = Ab.ravel()
    view(bb, np.uint8)[:] = Bbytes
    view(bc, np.float32)[:] = 0
    for b in (ba, bb, bc):
        b.sync(SYNC_TO)
    ts = []
    for i in range(a.warmup + a.iters):
        t0 = time.perf_counter()
        st = k.run(ba, bb, bc)
        t1 = time.perf_counter()
        if i >= a.warmup:
            ts.append((t1 - t0) * 1e6)
    bc.sync(SYNC_FROM)
    C = view(bc, np.float32).reshape(M, N).copy()
    ref = bf16_round(A).astype(np.float64) @ bf16_round(W.astype(np.float32)).astype(np.float64).T
    e = nmse(C, ref)
    C64 = C.astype(np.float64)
    cos = float(np.sum(C64 * ref) / (np.linalg.norm(C64) * np.linalg.norm(ref) + 1e-300))
    p50 = statistics.median(ts)
    print(f"[qgemm {dt}] M={M} N={N} K={K} (nb={nb}) NMSE={e:.3e} cos={cos:.8f} p50_us={p50:.1f} "
          f"TFLOPS-eq={2.0 * M * N * K / (p50 * 1e-6) / 1e12:.3f} weight_GB/s={Bbytes.nbytes / (p50 * 1e-6) / 1e9:.2f}")
    return 0 if e <= a.nmse_max else 1


def cmd_fa(a):
    """K4 flash-attention prefill vs FP64 softmax attention (causal)."""
    k = Kernel(a.xclbin, a.insts)
    D, Lq, Lk = a.D, a.Lq, a.Lk
    rng = np.random.default_rng(5)
    Q = (rng.standard_normal((Lq, D)) * 0.5).astype(np.float32)
    K = (rng.standard_normal((Lk, D)) * 0.5).astype(np.float32)
    V = rng.standard_normal((Lk, D)).astype(np.float32)
    Qb, Kb, Vb = to_bf16_bits(Q), to_bf16_bits(K), to_bf16_bits(V)
    KV = np.zeros((Lk // 32, 2, 32, D), dtype=np.uint16)
    KV[:, 0] = Kb.reshape(Lk // 32, 32, D)
    KV[:, 1] = Vb.reshape(Lk // 32, 32, D)
    bq, bkv, bo = k.bo(Qb.nbytes, 3), k.bo(KV.nbytes, 4), k.bo(Lq * D * 4, 5)
    view(bq, np.uint16)[:] = Qb.ravel(); view(bkv, np.uint16)[:] = KV.ravel(); view(bo, np.float32)[:] = 0
    for b in (bq, bkv, bo):
        b.sync(SYNC_TO)
    ts = []
    for i in range(a.warmup + a.iters):
        t0 = time.perf_counter(); k.run(bq, bkv, bo); t1 = time.perf_counter()
        if i >= a.warmup:
            ts.append((t1 - t0) * 1e6)
    bo.sync(SYNC_FROM)
    O = view(bo, np.float32).reshape(Lq, D).copy()
    q, kk, v = (bf16_round(x).astype(np.float64) for x in (Q, K, V))
    s = (q @ kk.T) / np.sqrt(D)
    if a.causal:
        s = np.where(np.arange(Lk)[None, :] > np.arange(Lq)[:, None], -np.inf, s)
    p = np.exp(s - s.max(axis=1, keepdims=True)); p /= p.sum(axis=1, keepdims=True)
    ref = p @ v
    e = nmse(O, ref)
    print(f"[fa] D={D} Lq={Lq} Lk={Lk} causal={a.causal} NMSE={e:.3e} max_abs={np.max(np.abs(O - ref)):.3e} p50_us={statistics.median(ts):.1f}")
    return 0 if e <= a.nmse_max else 1


def cmd_kchunk(a):
    """K1.5 accumulate_c on silicon: C = A[:, :K0] B[:, :K0]^T (plain xclbin) then C += A[:, K0:] B[:, K0:]^T
    (accumulate xclbin, --xclbin2/--insts2) must equal the single-pass FP64 reference."""
    k0 = Kernel(a.xclbin, a.insts)
    k1 = Kernel(a.xclbin2, a.insts2)
    M, N, K, K0 = a.M, a.N, a.K, a.K0
    K1 = K - K0
    rng = np.random.default_rng(9)
    A = rng.standard_normal((M, K)).astype(np.float32)
    B = rng.standard_normal((N, K)).astype(np.float32)
    A0, A1 = to_bf16_bits(A[:, :K0]), to_bf16_bits(A[:, K0:])
    B0, B1 = to_bf16_bits(B[:, :K0]), to_bf16_bits(B[:, K0:])
    bufs0 = [k0.bo(A0.nbytes, 3), k0.bo(B0.nbytes, 4), k0.bo(M * N * 4, 5)]
    view(bufs0[0], np.uint16)[:] = A0.ravel(); view(bufs0[1], np.uint16)[:] = B0.ravel(); view(bufs0[2], np.float32)[:] = 0
    for b in bufs0: b.sync(SYNC_TO)
    k0.run(*bufs0)
    bufs0[2].sync(SYNC_FROM)
    C0 = view(bufs0[2], np.float32).reshape(M, N).copy()
    bufs1 = [k1.bo(A1.nbytes, 3), k1.bo(B1.nbytes, 4), k1.bo(M * N * 4, 5), k1.bo(M * N * 4, 6)]
    view(bufs1[0], np.uint16)[:] = A1.ravel(); view(bufs1[1], np.uint16)[:] = B1.ravel()
    view(bufs1[2], np.float32)[:] = C0.ravel(); view(bufs1[3], np.float32)[:] = 0
    for b in bufs1: b.sync(SYNC_TO)
    k1.run(*bufs1)
    bufs1[3].sync(SYNC_FROM)
    C = view(bufs1[3], np.float32).reshape(M, N).copy()
    ref = bf16_round(A).astype(np.float64) @ bf16_round(B).astype(np.float64).T
    e = nmse(C, ref)
    bad = nmse(view(bufs1[3], np.float32).reshape(M, N) * 0 + C0, ref)   # chunk-0-only (what an overwrite bug leaves behind)
    print(f"[kchunk accumulate_c] K={K}={K0}+{K1}: NMSE(two-chunk)={e:.3e}  (chunk0-only NMSE={bad:.3e}, must be >> )")
    return 0 if e <= a.nmse_max else 1


def cmd_ctx(a):
    """G-CTX: Q4_K <-> Q6_K hw_context switch latency (two registered xclbins, alternating runs)."""
    kx = [Kernel(a.xclbin, a.insts), Kernel(a.xclbin2, a.insts2)]
    M, K = a.M, a.K
    nb = K // 256
    cfg = [("q4_k", a.N), ("q6_k", a.N2)]
    runs = []
    for kern, (dt, n) in zip(kx, cfg):
        blk = random_blocks(dt, n, nb)
        A = to_bf16_bits(np.random.default_rng(1).standard_normal((M, K)).astype(np.float32))
        bufs = [kern.bo(A.nbytes, 3), kern.bo(blk.size, 4), kern.bo(M * n * 4, 5)]
        view(bufs[0], np.uint16)[:] = A.ravel(); view(bufs[1], np.uint8)[:] = blk.reshape(-1)
        for b in bufs: b.sync(SYNC_TO)
        runs.append((kern, bufs))
    def t(i):
        t0 = time.perf_counter(); runs[i][0].run(*runs[i][1]); return (time.perf_counter() - t0) * 1e6
    for _ in range(5): t(0); t(1)
    same0 = [t(0) for _ in range(a.iters)]
    same1 = [t(1) for _ in range(a.iters)]
    alt = []
    for _ in range(a.iters):
        alt.append(t(0)); alt.append(t(1))
    m = statistics.median
    print(f"[G-CTX] two hw_contexts coexist OK. same-ctx p50: q4k={m(same0):.1f} us q6k={m(same1):.1f} us | "
          f"alternating p50={m(alt):.1f} us -> switch overhead ~{m(alt) - (m(same0) + m(same1)) / 2:.1f} us/run")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("load", cmd_load), ("dma", cmd_dma), ("gemm", cmd_gemm), ("qgemm", cmd_qgemm), ("fa", cmd_fa), ("kchunk", cmd_kchunk), ("ctx", cmd_ctx)):
        s = sp.add_parser(name)
        s.add_argument("--xclbin", required=True)
        s.add_argument("--insts", required=True)
        s.add_argument("--bytes", type=int, default=1 << 20)
        s.add_argument("--iters", type=int, default=50)
        s.add_argument("--warmup", type=int, default=5)
        s.add_argument("--no-verify", action="store_true")
        s.add_argument("--M", type=int, default=64)
        s.add_argument("--N", type=int, default=256)
        s.add_argument("--K", type=int, default=256)
        s.add_argument("--dtype", default="q4_k", choices=["q4_k", "q5_k", "q6_k"])
        s.add_argument("--N2", type=int, default=128)
        s.add_argument("--xclbin2")
        s.add_argument("--insts2")
        s.add_argument("--K0", type=int, default=1024)
        s.add_argument("--D", type=int, default=128)
        s.add_argument("--Lq", type=int, default=512)
        s.add_argument("--Lk", type=int, default=256)
        s.add_argument("--causal", type=int, default=1)
        s.add_argument("--nmse-max", type=float, default=1e-5)
        s.set_defaults(fn=fn)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
