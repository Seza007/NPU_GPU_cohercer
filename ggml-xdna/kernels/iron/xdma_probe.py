#!/usr/bin/env python3
"""IRON K0 DMA probe generator for AMD XDNA 2 (Krackan 1, AIE2P `npu2`).

Targets mlir-aie >= 1.4 (modern `aie.iron` API: ObjectFifo / Worker / Runtime /
Program, `@iron.jit` compile-only mode). Produces `xdma_probe.xclbin` +
`xdma_probe.insts.bin` with the XRT kernel ABI used by `xdna-probe`:

    kernel "MLIR_AIE":  (opcode=3, instr_bo, n_instr_words, bo_in, bo_out)

Modes (G-LAT / G-BW / G-SYNC microbenchmarks):
  loopback    Shim -> MemTile -> Shim, `cols` columns, no compute core. Isolates
              ShimDMA + MemTile bandwidth. Preferred for G-BW.
  passthrough Shim -> MemTile -> ComputeTile (memcpy kernel) -> MemTile -> Shim.
  empty       One tiny transfer (4 KiB), for pure submission-latency (G-LAT).

IMPORTANT: the transfer size baked into the instruction stream is
`--bytes` (default M*N*2). `xdna-probe` G-BW sweeps BO sizes but replays the
SAME instruction stream, so only the BO size equal to `--bytes` is a valid
bandwidth sample. Compile once per size you want to measure.

Usage:
  xdma_probe.py --dev npu2 --bytes 16777216 --cols 8 --mode loopback \
      --xclbin-path out.xclbin --insts-path out.insts.bin
"""

import argparse
import json
import sys

try:  # modern IRON (mlir-aie >= 1.4); absent outside the ironenv (describe-only still works)
    import aie.iron as iron
    import numpy as np
    from aie.iron import CompileTime, In, Out
    HAVE_IRON = True
except ImportError:  # pragma: no cover
    HAVE_IRON = False

LINE_BYTES = 4096  # per-ObjectFifo element (one 4 KiB line, DMA friendly)


def _cfg(args):
    cols = args.cols
    total = args.bytes if args.bytes else args.M * args.N * 2
    if args.mode == "empty":
        total = LINE_BYTES * cols
    if not (1 <= cols <= 8):
        raise SystemExit(f"cols must be 1..8, got {cols}")
    if total % (LINE_BYTES * cols) != 0:
        raise SystemExit(f"bytes ({total}) must be a multiple of {LINE_BYTES} * cols ({LINE_BYTES * cols})")
    return cols, total


def describe(args):
    cols, total = _cfg(args)
    return {
        "device": "npu2",
        "mode": args.mode,
        "cols": cols,
        "total_bytes": total,
        "bytes_per_col": total // cols,
        "line_bytes": LINE_BYTES,
        "lines_per_col": total // cols // LINE_BYTES,
        "kernel_abi": "MLIR_AIE(opcode=3, instr, n_words, in, out)",
    }


def build_design(cols, total_bytes, mode):
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import ObjectFifo, Program, Runtime, Worker, kernels

    xfr = np.int32
    line_elems = LINE_BYTES // 4
    total_elems = total_bytes // 4
    line_ty = np.ndarray[(line_elems,), np.dtype[xfr]]
    tensor_ty = np.ndarray[(total_elems,), np.dtype[xfr]]

    of_ins = [ObjectFifo(line_ty, name=f"in{c}") for c in range(cols)]
    workers = []
    if mode in ("loopback", "empty"):
        of_outs = [of.cons().forward() for of in of_ins]
    else:
        of_outs = [ObjectFifo(line_ty, name=f"out{c}") for c in range(cols)]
        passthrough_fn = kernels.passthrough(tile_size=line_elems, dtype=xfr)
        lines_per_col = total_elems // cols // line_elems

        def core_fn(of_in, of_out, pt):
            for _ in iron.controlflow.range_(lines_per_col):
                eo = of_out.acquire(1)
                ei = of_in.acquire(1)
                pt(ei, eo, line_elems)
                of_in.release(1)
                of_out.release(1)

        workers = [
            Worker(core_fn, [of_ins[c].cons(), of_outs[c].prod(), passthrough_fn], while_true=False)
            for c in range(cols)
        ]

    taps = TensorAccessPattern.full((total_elems,)).partition(cols)
    in_prods = [of.prod() for of in of_ins]
    out_conses = [of.cons() for of in of_outs]

    def sequence(a, b, in_hs, out_hs):
        for i in range(len(in_hs)):
            in_hs[i].fill(a, taps[i])
        for i in range(len(out_hs)):
            out_hs[i].drain(b, taps[i], wait=True)

    rt = Runtime(sequence, [tensor_ty, tensor_ty, in_prods, out_conses])
    return Program(iron.get_current_device(), rt, workers=workers).resolve_program()


if HAVE_IRON:

    @iron.jit
    def xdma_probe(a_in: In, b_out: Out, *, cols_: CompileTime[int], total_: CompileTime[int], mode_: CompileTime[str]):
        return build_design(cols_, total_, mode_)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="IRON K0 DMA probe (AIE2P npu2)")
    p.add_argument("--M", type=int, default=64)
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--K", type=int, default=64, help="unused (CLI-uniform)")
    p.add_argument("--cols", type=int, default=8)
    p.add_argument("--bytes", type=int, default=0, help="total bytes moved per direction (default M*N*2)")
    p.add_argument("--mode", default="loopback", choices=["loopback", "passthrough", "empty"])
    p.add_argument("--dev", default="npu2", choices=["npu2"])
    p.add_argument("--describe", action="store_true")
    p.add_argument("--emit-mlir", nargs="?", const="-", default=None)
    p.add_argument("--xclbin-path", default=None)
    p.add_argument("--insts-path", default=None)
    args = p.parse_args(argv)

    cols, total = _cfg(args)
    if args.describe or (args.emit_mlir is None and args.xclbin_path is None):
        print(json.dumps(describe(args), indent=2))
        return 0

    if not HAVE_IRON:
        raise SystemExit("mlir-aie (aie.iron) not importable; use the ironenv python")
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device

    set_current_device(from_name("npu2", n_cols=None))  # full 8-col array (default is 1 col)

    n_el = total // 4
    kw = dict(
        a_in=np.ndarray[(n_el,), np.dtype[np.int32]],
        b_out=np.ndarray[(n_el,), np.dtype[np.int32]],
        cols_=cols,
        total_=total,
        mode_=args.mode,
    )
    spec = xdma_probe.specialize(**kw)
    if args.emit_mlir is not None:
        text = spec.as_mlir()
        if args.emit_mlir == "-":
            sys.stdout.write(str(text))
        else:
            open(args.emit_mlir, "w").write(str(text))
        if args.xclbin_path is None:
            return 0
    spec.compile(xclbin_path=args.xclbin_path, inst_path=args.insts_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
