#!/usr/bin/env python3
"""Warm CPU MoE expert GGUF byte ranges into page cache within cgroup limits.

Stdlib-only Python 3.10+. Uses ``cohercer.read_gguf_model_tensors`` to compute
exact tensor byte extents, merges adjacent ranges, and reads them in large
``os.pread`` chunks from an ``O_RDONLY`` descriptor while respecting the
current cgroup's ``memory.high - headroom`` budget. ``memory.high`` (the soft
ceiling the scope was sized around) is authoritative; ``memory.max`` is only a
fallback when ``memory.high`` is unlimited. The helper checks the live
``memory.current`` *before* every chunk, so warm-up never pushes the scope past
``memory.high``. A ``mincore`` scan skips pages the server already faulted in,
``POSIX_FADV_WILLNEED`` starts the kernel readahead ahead of each ``pread``, and
an optional ``--max-bytes`` cap bounds the total read.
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

# K-W1 (2026-12-12): 8 MiB pread chunks over a USB NTFS SSD left the warm-up
# near the 12 s target. Read larger chunks, hint the kernel readahead with
# POSIX_FADV_WILLNEED, and skip pages that are already resident. The budget is
# still checked before every chunk, counting the full advised window, so the
# warm-up's own reads stay below memory.high minus headroom. Concurrent server
# allocations between the check and the read are not bounded (best effort).
CHUNK_BYTES = 32 * 1024 * 1024
# K-W1: the scope's MemoryHigh already carries launch_guard's 1 GiB safety
# margin (scope_phys - margin), so a second 256 MiB reserve both stopped the
# warm-up short of high and double-counted the server's own resident GGUF pages.
# Keep only a small reserve for the check-then-read race.
HEADROOM_BYTES = 128 * 1024 * 1024  # check-to-read race + concurrent scope growth
READAHEAD_BYTES = 64 * 1024 * 1024
DEFAULT_HEALTH_TIMEOUT_S = 600.0
HEALTH_POLL_INTERVAL_S = 0.25
_PAGE_BYTES = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
_PROT_READ = 0x1
_MAP_SHARED = 0x1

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


def _scope_limit_bytes(
    cgroup_dir: Path,
) -> tuple[int | None, int, str | None]:
    """Return ``(limit, current, error)`` for the current cgroup's memory files.

    ``limit`` is the binding soft/hard ceiling: ``memory.high`` when finite,
    otherwise ``memory.max``; when both are finite the smaller wins so a
    pathological ``high > max`` scope is still capped at ``max``. ``error`` is
    ``"cgroup_unknown"`` when a required file cannot be read and
    ``"no_scope_limit"`` when both ceilings are ``"max"``.
    """
    if cgroup_dir is None:
        return None, 0, "cgroup_unknown"
    try:
        high_raw = (cgroup_dir / "memory.high").read_text(encoding="utf-8").strip()
        max_raw = (cgroup_dir / "memory.max").read_text(encoding="utf-8").strip()
        current = int((cgroup_dir / "memory.current").read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None, 0, "cgroup_unknown"
    high = int(high_raw) if high_raw != "max" else None
    hard = int(max_raw) if max_raw != "max" else None
    if high is None:
        limit = hard
    elif hard is None:
        limit = high
    else:
        limit = min(high, hard)
    if limit is None:
        return None, current, "no_scope_limit"
    return limit, current, None


def read_cgroup_budget(
    cgroup_dir: Path | None,
    headroom_bytes: int = HEADROOM_BYTES,
) -> tuple[int, int, int] | None:
    """Return ``(limit, current, available)`` bytes for the current cgroup.

    ``available`` is the bytes this helper may still read without crossing
    ``limit - headroom``. Returns ``None`` when the files cannot be read or no
    finite limit exists.
    """
    limit, current, error = (
        _scope_limit_bytes(cgroup_dir) if cgroup_dir is not None else (None, 0, "cgroup_unknown")
    )
    if limit is None or error is not None:
        return None
    return limit, current, max(limit - headroom_bytes - current, 0)


def check_cgroup_budget(
    cgroup_dir: Path | None,
    chunk_bytes: int,
    headroom_bytes: int = HEADROOM_BYTES,
) -> tuple[bool, str | None]:
    """Check whether ``memory.current + chunk <= limit - headroom``.

    ``memory.high`` is the scope's soft ceiling and the value cohercer sizes the
    scope around, so it is authoritative; ``memory.max`` is only consulted when
    ``memory.high`` is ``"max"`` (a calibration scope). ``current + chunk`` must
    stay below the limit minus a small headroom before every read, so a warm-up
    can never push the scope past ``memory.high``.

    Fails closed: returns ``(False, "cgroup_unknown")`` if the cgroup or any
    required memory file cannot be read, and ``(False, "no_scope_limit")`` if
    both ``memory.high`` and ``memory.max`` are ``"max"``.
    """
    if cgroup_dir is None:
        return False, "cgroup_unknown"
    limit, current, error = _scope_limit_bytes(cgroup_dir)
    if error is not None:
        return False, error
    assert limit is not None
    if (current + chunk_bytes) > (limit - headroom_bytes):
        return False, "budget_high"
    return True, None


def cgroup_allows_chunk(
    cgroup_dir: Path | None,
    chunk_bytes: int,
    headroom_bytes: int = HEADROOM_BYTES,
) -> bool:
    """Return True if ``memory.current + chunk <= memory.high - headroom``."""
    allowed, _reason = check_cgroup_budget(cgroup_dir, chunk_bytes, headroom_bytes=headroom_bytes)
    return allowed


_LIBC: ctypes.CDLL | None = None


def _libc() -> ctypes.CDLL | None:
    """Load libc once and declare the mmap/mincore signatures used below."""
    global _LIBC
    if _LIBC is not None:
        return _LIBC
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc.mmap.restype = ctypes.c_void_p
        libc.mmap.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long,
        ]
        libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        libc.munmap.restype = ctypes.c_int
        libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
        libc.mincore.restype = ctypes.c_int
        _LIBC = libc
    except (OSError, AttributeError):
        _LIBC = None
    return _LIBC


def _fadvise_willneed(fd: int, start: int, length: int) -> None:
    """Hint the kernel to read ``[start, start + length)`` ahead of ``pread``."""
    if length <= 0 or not hasattr(os, "posix_fadvise"):
        return
    try:
        os.posix_fadvise(fd, start, length, os.POSIX_FADV_WILLNEED)
    except OSError:
        pass


def _resident_subranges(
    fd: int,
    start: int,
    end: int,
    *,
    file_size: int | None = None,
) -> list[tuple[int, int]]:
    """Return ``[start, end)`` pieces whose page-cache pages are already resident.

    Uses ``mincore(2)`` on a read-only ``mmap`` of the range. This is advisory:
    on any error the range is treated as non-resident so the caller falls back
    to a normal ``pread`` (never a correctness or safety failure).
    """
    if end <= start:
        return []
    page = _PAGE_BYTES
    aligned_start = start - (start % page)
    aligned_end = end + (-end % page)
    if file_size is not None:
        aligned_end = min(aligned_end, file_size)
        if aligned_end <= aligned_start:
            return []
    length = aligned_end - aligned_start
    if length <= 0:
        return []
    libc = _libc()
    if libc is None:
        return []
    addr = libc.mmap(None, length, _PROT_READ, _MAP_SHARED, fd, aligned_start)
    if not addr or addr == ctypes.c_void_p(-1).value:
        return []
    try:
        npages = (length + page - 1) // page
        vec = (ctypes.c_ubyte * npages)()
        if libc.mincore(ctypes.c_void_p(addr), length, ctypes.cast(vec, ctypes.c_void_p)) != 0:
            return []
        resident: list[tuple[int, int]] = []
        for idx in range(npages):
            if not (vec[idx] & 0x1):
                continue
            lo = aligned_start + idx * page
            hi = lo + page
            a, b = max(lo, start), min(hi, end)
            if a >= b:
                continue
            if resident and resident[-1][1] >= a:
                resident[-1] = (resident[-1][0], max(resident[-1][1], b))
            else:
                resident.append((a, b))
        return resident
    finally:
        libc.munmap(ctypes.c_void_p(addr), length)


def _missing_subranges(
    span: tuple[int, int],
    resident: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Complement of ``resident`` inside ``span``."""
    start, end = span
    missing: list[tuple[int, int]] = []
    cursor = start
    for r_start, r_end in resident:
        if r_end <= cursor:
            continue
        if r_start > cursor:
            missing.append((cursor, min(r_start, end)))
        cursor = max(cursor, r_end)
        if cursor >= end:
            break
    if cursor < end:
        missing.append((cursor, end))
    return [(a, b) for a, b in missing if b > a]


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
    max_bytes: int | None = None,
    skip_resident: bool = False,
    proc_cgroup: Path = Path("/proc/self/cgroup"),
    cgroup_root: Path = Path("/sys/fs/cgroup"),
    parent_pid: int | None = None,
    stats: dict[str, Any] | None = None,
) -> tuple[int, str]:
    """Read ``ranges`` in ``chunk_bytes`` ``os.pread`` chunks within cgroup budget.

    ``max_bytes`` is an optional explicit cap on bytes read (a byte budget, not a
    snapshot of the live headroom). The live budget is checked before every chunk
    against ``memory.current``, which already includes the server's resident GGUF
    pages, so charging those pages again against the warm-up headroom would stop
    it early; only the pages this helper still has to fault in are read.
    ``skip_resident`` uses ``mincore`` to omit pages the server has already
    faulted in, saving USB bandwidth and keeping resident experts off the budget.
    Each per-chunk check budgets the whole ``WILLNEED`` window (not just the
    ``pread`` size) plus headroom, so asynchronous readahead is covered. It is a
    snapshot check: concurrent server allocations between check and read are
    only covered by ``headroom_bytes``.
    """
    cgroup_dir = resolve_cgroup_dir(proc_cgroup=proc_cgroup, cgroup_root=cgroup_root)
    allowed, init_reason = check_cgroup_budget(cgroup_dir, 0, headroom_bytes=headroom_bytes)
    if not allowed and init_reason in ("cgroup_unknown", "no_scope_limit"):
        return 0, init_reason
    budget = read_cgroup_budget(cgroup_dir, headroom_bytes=headroom_bytes)
    if stats is not None:
        stats["budget_bytes"] = budget[2] if budget is not None else None
        stats["limit_bytes"] = budget[0] if budget is not None else None
        stats["current_bytes"] = budget[1] if budget is not None else None
        stats["resident_skipped_bytes"] = 0
        stats["planned_bytes"] = 0
        stats["read_bytes"] = 0
    if max_bytes is not None and max_bytes <= 0:
        return 0, "byte_budget"

    bytes_read = 0
    stop_reason = "complete"
    resident_skipped = 0

    by_path: dict[str, list[tuple[int, int]]] = {}
    for item in ranges:
        by_path.setdefault(str(item["path"]), []).append((int(item["start"]), int(item["end"])))

    def _finish(reason: str) -> tuple[int, str]:
        if stats is not None:
            stats["resident_skipped_bytes"] = resident_skipped
            stats["read_bytes"] = bytes_read
        return bytes_read, reason

    for path_str, spans in by_path.items():
        fd = os.open(path_str, os.O_RDONLY)
        try:
            try:
                file_size = os.fstat(fd).st_size
            except OSError:
                file_size = None
            pieces: list[tuple[int, int]] = []
            for start, end in spans:
                if skip_resident:
                    resident = _resident_subranges(fd, start, end, file_size=file_size)
                    resident_skipped += sum(b - a for a, b in resident)
                    pieces.extend(_missing_subranges((start, end), resident))
                else:
                    pieces.append((start, end))
            if stats is not None:
                stats["planned_bytes"] = stats.get("planned_bytes", 0) + sum(b - a for a, b in pieces)
            for piece_start, piece_end in pieces:
                pos = piece_start
                advised_end = piece_start
                while pos < piece_end:
                    if parent_pid is not None and os.getppid() != parent_pid:
                        return _finish("parent_exited")
                    to_read = min(chunk_bytes, piece_end - pos)
                    if max_bytes is not None:
                        remaining = max_bytes - bytes_read
                        if remaining <= 0:
                            # More non-resident bytes remain than the caller's cap allows.
                            return _finish("byte_budget")
                        to_read = min(to_read, remaining)
                    # Budget the whole advised window plus readahead still in
                    # flight from the previous hint: memory.current may not yet
                    # include pages the kernel is populating asynchronously.
                    advise_len = max(to_read, min(READAHEAD_BYTES, piece_end - pos))
                    outstanding = max(0, advised_end - (pos + advise_len)) if advised_end > pos else 0
                    need = advise_len + outstanding
                    chunk_ok, chunk_reason = check_cgroup_budget(
                        cgroup_dir, need, headroom_bytes=headroom_bytes
                    )
                    if not chunk_ok:
                        return _finish(chunk_reason or "budget_high")
                    _fadvise_willneed(fd, pos, advise_len)
                    advised_end = max(advised_end, pos + advise_len)
                    data = os.pread(fd, to_read, pos)
                    if not data:
                        return _finish("eof")
                    bytes_read += len(data)
                    pos += len(data)
        finally:
            os.close(fd)

    return _finish(stop_reason)


def _log_result(
    seconds: float,
    bytes_read: int,
    stop_reason: str,
    *,
    read_seconds: float | None = None,
    health_wait_seconds: float | None = None,
    stats: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "seconds": round(seconds, 4),
        "bytes_read": bytes_read,
        "stop_reason": stop_reason,
    }
    if read_seconds is not None:
        payload["read_seconds"] = round(read_seconds, 4)
    if health_wait_seconds is not None:
        payload["health_wait_seconds"] = round(health_wait_seconds, 4)
    if stats:
        for key in (
            "read_bytes",
            "planned_bytes",
            "resident_skipped_bytes",
            "budget_bytes",
            "limit_bytes",
            "current_bytes",
        ):
            if stats.get(key) is not None:
                payload[key] = stats[key]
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
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        metavar="N",
        help="Explicit cap on bytes read (the live memory.high check still runs per chunk).",
    )
    parser.add_argument(
        "--skip-resident",
        action="store_true",
        default=False,
        help="Use mincore(2) to skip pages already resident (cohercer --warm-experts sets this).",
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
    health_wait_seconds: float | None = None
    parent_pid: int | None = None
    if args.wait_health:
        parent_pid = os.getppid()
        _set_pdeathsig()
        health_start = time.monotonic()
        if not wait_for_health(args.wait_health, parent_pid=parent_pid):
            health_wait_seconds = time.monotonic() - health_start
            if os.getppid() != parent_pid:
                _log_result(
                    time.monotonic() - t0, 0, "parent_exited",
                    health_wait_seconds=health_wait_seconds,
                )
                return 0
            _log_result(
                time.monotonic() - t0, 0, "health_timeout",
                health_wait_seconds=health_wait_seconds,
            )
            return 1
        health_wait_seconds = time.monotonic() - health_start

    stats: dict[str, Any] = {}
    read_start = time.monotonic()
    bytes_read, stop_reason = warm_ranges(
        ranges,
        max_bytes=args.max_bytes,
        skip_resident=args.skip_resident,
        parent_pid=parent_pid,
        stats=stats,
    )
    read_seconds = time.monotonic() - read_start
    _log_result(
        time.monotonic() - t0,
        bytes_read,
        stop_reason,
        read_seconds=read_seconds,
        health_wait_seconds=health_wait_seconds,
        stats=stats,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
