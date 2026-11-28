"""Shared helpers for the ggml-xdna IRON generators (mlir-aie >= 1.4, AIE2P `npu2`)."""

import json
import os
import sys
from pathlib import Path

AIE2P_L1_BYTES = 64 * 1024
AIE2P_MEMTILE_BYTES = 512 * 1024
NPU2_ROWS = 4          # compute rows 2..5
NPU2_MAX_COLS = 8

try:
    import aie.iron as iron  # noqa: F401
    HAVE_IRON = True
except ImportError:  # describe-only use outside the ironenv
    HAVE_IRON = False


def kobj_dir() -> Path:
    """Directory holding Peano-compiled kernel objects (written by compile_kernels.sh)."""
    d = os.environ.get("GGML_XDNA_KOBJ_DIR")
    if d:
        return Path(d)
    return Path(os.environ.get("GGML_XDNA_KERNEL_CACHE", Path.home() / ".cache/ggml-xdna/kernels")) / "build"


def kobj(name: str) -> str:
    p = kobj_dir() / name
    if not p.is_file():
        raise SystemExit(f"kernel object {p} missing - run kernels/compile_kernels.sh (it compiles kernels/aie2p/*.cc first)")
    return str(p)


def bf16_dtype():
    from ml_dtypes import bfloat16
    return bfloat16


def run_cli(jit_fn, kwargs: dict, args, summary: dict) -> int:
    """Standard `--describe / --emit-mlir / --xclbin-path --insts-path` dispatcher."""
    if args.describe or (args.emit_mlir is None and args.xclbin_path is None):
        print(json.dumps(summary, indent=2))
        return 0
    if not HAVE_IRON:
        raise SystemExit("mlir-aie (aie.iron) not importable; use the ironenv python")
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device

    set_current_device(from_name("npu2", n_cols=None))  # full 8-col array (default would be 1 col)
    spec = jit_fn.specialize(**kwargs)
    if args.emit_mlir is not None:
        text = str(spec.as_mlir())
        if args.emit_mlir == "-":
            sys.stdout.write(text)
        else:
            Path(args.emit_mlir).write_text(text)
        if args.xclbin_path is None:
            return 0
    if not args.insts_path:
        raise SystemExit("--insts-path is required with --xclbin-path")
    spec.compile(xclbin_path=args.xclbin_path, inst_path=args.insts_path)
    return 0


def add_output_args(p):
    p.add_argument("--describe", action="store_true", help="print JSON tiling / L1 summary and exit")
    p.add_argument("--emit-mlir", nargs="?", const="-", default=None)
    p.add_argument("--xclbin-path", default=None)
    p.add_argument("--insts-path", default=None)
