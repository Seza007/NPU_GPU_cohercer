#!/usr/bin/env python3
"""Warm CPU MoE expert GGUF byte ranges into page cache within cgroup limits.

Stdlib-only Python 3.10+. Uses ``cohercer.read_gguf_model_tensors`` to compute
exact tensor byte extents, merges adjacent ranges, and reads them in 8 MiB
``os.pread`` chunks from an ``O_RDONLY`` descriptor while respecting the
current cgroup's ``memory.high - 256 MiB`` headroom.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
from typing import Any
import urllib.error
import urllib.request

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import cohercer  # noqa: E402

CHUNK_BYTES = 8 * 1024 * 1024
HEADROOM_BYTES = 256 * 1024 * 1024
DEFAULT_HEALTH_TIMEOUT_S = 600.0
HEALTH_POLL_INTERVAL_S = 0.25

# Mirrors the tensors cohercer's ``--cpu-moe-layers`` regex selects, including the
# Qwen3.5 MoE ``*_chexps`` and ``gate_up`` variants (WP-L4a review: warm the same set).
_EXPERT_WEIGHT_RE = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down|gate_up)_(?:ch)?exps\.weight$")


def compute_expert_ranges(
    gguf_path: str | Path,
    n_cpu_moe: int | None = None,
    mtp_layer: int | None = None,
    *,
    layers: frozenset[int] | set[int] | None = None,
) -> list[dict[str, Any]]:
    """Compute merged ``[start, end)`` byte ranges for CPU MoE expert tensors.

    ``n_cpu_moe`` selects the first-N rule and ``layers`` an explicit block-index
    set (as emitted for ``cohercer --cpu-moe-layers``). At least one of them is
    required; the explicit set wins over N. ``mtp_layer`` adds that block on top
    of either selection, because cohercer emits a second ``-ot`` for the MTP
    block and llama.cpp applies both.
    """
    if layers is None:
        if n_cpu_moe is None:
            raise ValueError("compute_expert_ranges needs n_cpu_moe or layers")
        if n_cpu_moe < 0:
            raise ValueError(f"n_cpu_moe must be >= 0, got {n_cpu_moe}")
    if mtp_layer is not None and mtp_layer < 0:
        raise ValueError(f"mtp_layer must be >= 0, got {mtp_layer}")
    selected = frozenset(int(layer) for layer in layers) if layers is not None else None
    mtp_block = int(mtp_layer) if mtp_layer is not None else None

    parsed = cohercer.read_gguf_model_tensors(gguf_path)
    default_path = str(parsed.get("path", gguf_path))
    data_offset = int(parsed.get("data_offset", 0))

    raw_by_path: dict[str, list[tuple[int, int]]] = {}
    for tensor in parsed.get("tensors", []):
        name = str(tensor["name"])
        match = _EXPERT_WEIGHT_RE.match(name)
        if not match:
            continue
        blk_idx = int(match.group(1))
        if mtp_block is not None and blk_idx == mtp_block:
            pass
        elif selected is not None:
            if blk_idx not in selected:
                continue
        elif blk_idx >= n_cpu_moe:
            continue
        nbytes = int(tensor["nbytes"])
        if nbytes <= 0:
            continue
        start = int(tensor.get("file_offset", data_offset + int(tensor.get("offset", 0))))
        t_path = str(tensor.get("path", default_path))
        raw_by_path.setdefault(t_path, []).append((start, start + nbytes))

    merged: list[dict[str, Any]] = []
    for path_key in sorted(raw_by_path):
        spans = sorted(raw_by_path[path_key])
        cur_start, cur_end = spans[0]
        for start, end in spans[1:]:
            if start <= cur_end:
                cur_end = max(cur_end, end)
            else:
                merged.append({
                    "path": path_key,
                    "start": cur_start,
                    "end": cur_end,
                    "bytes": cur_end - cur_start,
                })
                cur_start, cur_end = start, end
        merged.append({
            "path": path_key,
            "start": cur_start,
            "end": cur_end,
            "bytes": cur_end - cur_start,
        })
    return merged


def resolve_cgroup_dir(
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
) -> Path | None:
    """Resolve the current process's cgroup v2 directory, or ``None`` if unavailable."""
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    rel_path: str | None = None
    for line in lines:
        parts = line.split(":", 2)
        if len(parts) == 3 and parts[0] == "0":
            rel_path = parts[2].strip()
            break
    if rel_path is None:
        return None
    stripped = rel_path.lstrip("/")
    return cgroup_root / stripped if stripped else cgroup_root


def check_cgroup_budget(
    cgroup_dir: Path | None,
    chunk_bytes: int,
    headroom_bytes: int = HEADROOM_BYTES,
) -> tuple[bool, str | None]:
    """Check whether ``memory.current + chunk <= min(memory.high, memory.max) - headroom``.

    Fails closed: returns ``(False, "cgroup_unknown")`` if the cgroup or any
    required memory file cannot be read, and ``(False, "no_scope_limit")`` if
    both ``memory.high`` and ``memory.max`` are ``"max"``.
    """
    if cgroup_dir is None:
        return False, "cgroup_unknown"
    try:
        high_raw = (cgroup_dir / "memory.high").read_text(encoding="utf-8").strip()
        max_raw = (cgroup_dir / "memory.max").read_text(encoding="utf-8").strip()
        memory_current = int((cgroup_dir / "memory.current").read_text(encoding="utf-8").strip())
        finite_limits: list[int] = []
        if high_raw != "max":
            finite_limits.append(int(high_raw))
        if max_raw != "max":
            finite_limits.append(int(max_raw))
    except (OSError, ValueError):
        return False, "cgroup_unknown"

    if not finite_limits:
        return False, "no_scope_limit"

    limit = min(finite_limits)
    if (memory_current + chunk_bytes) > (limit - headroom_bytes):
        return False, "budget_high"
    return True, None


def cgroup_allows_chunk(
    cgroup_dir: Path | None,
    chunk_bytes: int,
    headroom_bytes: int = HEADROOM_BYTES,
) -> bool:
    """Return True if ``memory.current + chunk <= min(memory.high, memory.max) - headroom``."""
    allowed, _reason = check_cgroup_budget(cgroup_dir, chunk_bytes, headroom_bytes=headroom_bytes)
    return allowed


def _set_pdeathsig(sig: int = signal.SIGTERM) -> None:
    """Request ``sig`` when the parent process exits (Linux PR_SET_PDEATHSIG)."""
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        prctl = libc.prctl
        prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        prctl.restype = ctypes.c_int
        prctl(1, sig, 0, 0, 0)  # PR_SET_PDEATHSIG == 1
    except Exception:
        pass


def wait_for_health(
    url: str,
    timeout_s: float = DEFAULT_HEALTH_TIMEOUT_S,
    poll_interval_s: float = HEALTH_POLL_INTERVAL_S,
    *,
    parent_pid: int | None = None,
) -> bool:
    """Poll ``url`` until HTTP 200, ``timeout_s`` expires, or parent exits."""
    deadline = time.monotonic() + timeout_s
    while True:
        if parent_pid is not None and os.getppid() != parent_pid:
            return False
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if getattr(resp, "status", 200) == 200:
                    return True
        except (urllib.error.URLError, urllib.error.HTTPError, OSError, TimeoutError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(poll_interval_s, remaining))


def warm_ranges(
    ranges: list[dict[str, Any]],
    *,
    chunk_bytes: int = CHUNK_BYTES,
    headroom_bytes: int = HEADROOM_BYTES,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    parent_pid: int | None = None,
) -> tuple[int, str]:
    """Read ``ranges`` in ``chunk_bytes`` ``os.pread`` chunks within cgroup budget."""
    cgroup_dir = resolve_cgroup_dir(proc_cgroup=proc_cgroup, cgroup_root=cgroup_root)
    allowed, init_reason = check_cgroup_budget(cgroup_dir, 0, headroom_bytes=headroom_bytes)
    if not allowed and init_reason in ("cgroup_unknown", "no_scope_limit"):
        return 0, init_reason

    bytes_read = 0
    stop_reason = "complete"

    by_path: dict[str, list[tuple[int, int]]] = {}
    for item in ranges:
        by_path.setdefault(str(item["path"]), []).append((int(item["start"]), int(item["end"])))

    for path_str, spans in by_path.items():
        fd = os.open(path_str, os.O_RDONLY)
        try:
            for start, end in spans:
                pos = start
                while pos < end:
                    if parent_pid is not None and os.getppid() != parent_pid:
                        return bytes_read, "parent_exited"
                    to_read = min(chunk_bytes, end - pos)
                    chunk_ok, chunk_reason = check_cgroup_budget(
                        cgroup_dir, to_read, headroom_bytes=headroom_bytes
                    )
                    if not chunk_ok:
                        return bytes_read, chunk_reason or "budget_high"
                    data = os.pread(fd, to_read, pos)
                    if not data:
                        return bytes_read, "eof"
                    bytes_read += len(data)
                    pos += len(data)
        finally:
            os.close(fd)

    return bytes_read, stop_reason


def _log_result(seconds: float, bytes_read: int, stop_reason: str) -> None:
    payload = {
        "seconds": round(seconds, 4),
        "bytes_read": bytes_read,
        "stop_reason": stop_reason,
    }
    print(json.dumps(payload), file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``warm_ranges.py``."""
    parser = argparse.ArgumentParser(
        description="Warm CPU MoE expert GGUF byte ranges into page cache within cgroup limits.",
    )
    parser.add_argument("gguf", help="Path to the GGUF model file.")
    parser.add_argument(
        "--n-cpu-moe",
        type=int,
        default=None,
        help="Number of CPU MoE layers (blk.0..N-1); required unless --layers is given.",
    )
    parser.add_argument(
        "--layers",
        default=None,
        metavar="SPEC",
        help='Explicit CPU expert layer set such as "10-21" or "3,5,10-12" '
        "(wins over --n-cpu-moe).",
    )
    parser.add_argument(
        "--mtp-layer",
        type=int,
        default=None,
        help="Optional MTP block index; added on top of --n-cpu-moe or --layers.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print merged byte ranges JSON and exit.")
    parser.add_argument(
        "--wait-health",
        default=None,
        metavar="URL",
        help="Poll health endpoint URL up to 600s before reading.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.layers is not None:
        try:
            layers = cohercer.parse_cpu_moe_layers(args.layers)
        except cohercer.CohercerError as exc:
            parser.error(str(exc))
        # An explicit set plus the MTP block: cohercer emits both -ot regexes,
        # so both stay CPU-resident and both are warmed here.
        ranges = compute_expert_ranges(
            args.gguf, layers=layers, mtp_layer=args.mtp_layer
        )
    elif args.n_cpu_moe is not None:
        ranges = compute_expert_ranges(args.gguf, args.n_cpu_moe, mtp_layer=args.mtp_layer)
    else:
        parser.error("one of --n-cpu-moe or --layers is required")
        return 2
    if args.dry_run:
        print(
            json.dumps(
                {
                    "gguf": str(args.gguf),
                    "n_cpu_moe": args.n_cpu_moe,
                    "layers": sorted(layers) if args.layers is not None else None,
                    "mtp_layer": args.mtp_layer,
                    "total_bytes": sum(r["bytes"] for r in ranges),
                    "ranges": ranges,
                },
                indent=2,
            )
        )
        return 0

    t0 = time.monotonic()
    parent_pid: int | None = None
    if args.wait_health:
        parent_pid = os.getppid()
        _set_pdeathsig()
        if not wait_for_health(args.wait_health, parent_pid=parent_pid):
            if os.getppid() != parent_pid:
                _log_result(time.monotonic() - t0, 0, "parent_exited")
                return 0
            _log_result(time.monotonic() - t0, 0, "health_timeout")
            return 1

    bytes_read, stop_reason = warm_ranges(ranges, parent_pid=parent_pid)
    _log_result(time.monotonic() - t0, bytes_read, stop_reason)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
