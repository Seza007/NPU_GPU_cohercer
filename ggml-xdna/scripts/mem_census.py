#!/usr/bin/env python3
"""Memory census for one process: parse, sample, summarize (WP-M3).

Plan: ``docs/rust_qwen4_plan_r2.md`` section 5 (WP-M3) and B7, section 1.1/1.2.

The tool answers "where did the bytes go" for a llama.cpp / ggml-xdna run without
loading anything: it reads the target's ``/proc`` entries, the system ``meminfo``
and pressure files, the amdgpu sysfs counters, and (optionally) a cgroup v2
memory controller directory, then emits one JSON document with ``min``/``max``/
``last`` per metric plus a ``pools`` ledger shaped like plan section 1.2.

Two layers, so the parsers can be tested against committed fixture text and
never need a live ``/proc``:

* pure parsers (:func:`parse_smaps`, :func:`parse_proc_stat_faults` ...) accept
  file text and return plain dicts of **bytes**;
* :func:`sample_process` is the thin sampler that reads those files and calls
  the parsers, and :func:`summarize` folds the samples into the report.

Pool accounting note: the ``smaps_*`` groups summarize the mapping ``Size:``
(virtual bytes requested), because that is what plan section 1.2 budgets; the
resident counters are exposed separately as ``smaps_rss_bytes`` and
``smaps_pss_bytes``, per pool by ``rss_bytes``/``pss_bytes``.  For a lazy
file-backed GGUF mapping the size is huge and the resident set is the interesting
number (the PLE table is 10.73 GiB on disk and only touched rows are read), so
per-path GGUF residency is reported too.

Units: every ``*_bytes`` value in the output is bytes.  ``minflt``/``majflt`` are
page-fault counters, ``psi`` ``total`` is microseconds, and rates are per second.

Stdlib-only Python 3.10+; safe under ``python3 -I`` (no sibling imports, no
``sys.path`` changes).  The tool never opens a model file and never spawns a
process.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Iterable, Iterator

__all__ = [
    "GIB",
    "KIB",
    "MIB",
    "compute_deltas",
    "flatten_sample",
    "main",
    "parse_cgroup_memory",
    "parse_fdinfo_drm",
    "parse_meminfo",
    "parse_proc_io",
    "parse_proc_stat_faults",
    "parse_psi_memory",
    "parse_smaps",
    "parse_sysfs_mem_info",
    "sample_process",
    "summarize",
]

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3

# /proc/meminfo and /proc/PID/smaps label their counts "kB" but the kernel
# means KiB (1024 bytes); fdinfo/amdgpu spell the binary unit out.  Decimal
# MB/GB are kept for robustness against other fdinfo drivers.
_UNIT_BYTES: dict[str, int] = {
    "B": 1,
    "kB": KIB,
    "KB": KIB,
    "KiB": KIB,
    "KIB": KIB,
    "MiB": MIB,
    "MIB": MIB,
    "GiB": GIB,
    "GIB": GIB,
    "MB": 1000 ** 2,
    "GB": 1000 ** 3,
}

_CGROUP_EVENT_KEYS = ("oom", "oom_kill", "high", "max", "low")

_MEMINFO_KEYS = (
    "MemAvailable",
    "Cached",
    "AnonPages",
    "Unevictable",
    "Mlocked",
    "SwapFree",
)

_DRM_LINE_RE = re.compile(
    r"^drm-(memory|resident|total)-([A-Za-z0-9_-]+)\s*:\s*(\d+)\s*([A-Za-z]+)?\s*$"
)

# A smaps mapping header always starts with "start-end perms"; the attribute
# lines under it are not indented on current kernels, so the header is detected
# by shape rather than by leading whitespace.
_SMAPS_HEADER_RE = re.compile(r"^[0-9A-Fa-f]+-[0-9A-Fa-f]+\s+[rwxsSp-]{4}\s")

_SMAPS_GROUPS = (
    "anon_bytes",
    "file_gguf_bytes",
    "file_other_bytes",
    "heap_bytes",
    "accel_bytes",
    "dri_bytes",
)

_SKIP_FLATTEN = ("smaps.by_gguf_path", "smaps.by_gguf_path_rss")


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #


def _bytes_from_kb_token(token: str, default_unit: str = "kB") -> int:
    """Convert ``"132 kB"`` / ``"132"`` / ``"1 MiB"`` to bytes."""
    parts = token.split()
    if not parts:
        return 0
    value = int(float(parts[0]))
    unit = parts[1] if len(parts) > 1 else default_unit
    return value * _UNIT_BYTES.get(unit, KIB)


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


# --------------------------------------------------------------------------- #
# pure parsers
# --------------------------------------------------------------------------- #


def parse_smaps(source: str | Iterable[str]) -> dict[str, Any]:
    """Group ``/proc/PID/smaps`` mappings into the plan section 1.2 pools.

    ``source`` is the file text or any iterable of lines; lines are consumed
    once, so the sampler can stream a large ``smaps`` without holding it.

    Mapping ``Size:`` is attributed to exactly one group, in this order:
    ``[heap]``, ``/dev/accel/*``, ``/dev/dri/*``, a path containing ``.gguf``,
    any other absolute file path, and finally anything anonymous (no pathname,
    ``[stack]``, ``[vdso]``, ``[anon:*]``, ...).  ``Locked:`` is summed across
    every mapping, independent of the group.
    """
    lines = source.splitlines() if isinstance(source, str) else source
    totals: dict[str, Any] = {name: 0 for name in _SMAPS_GROUPS}
    totals["locked_bytes"] = 0
    totals["rss_bytes"] = 0
    totals["pss_bytes"] = 0
    totals["size_bytes"] = 0
    totals["entries"] = 0
    by_gguf_path: dict[str, int] = {}
    by_gguf_path_rss: dict[str, int] = {}

    entry: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal entry
        if entry is None:
            return
        size = entry["size"]
        rss = entry["rss"]
        path = entry["path"]
        totals["entries"] += 1
        totals["size_bytes"] += size
        totals["rss_bytes"] += rss
        totals["pss_bytes"] += entry["pss"]
        totals["locked_bytes"] += entry["locked"]

        if path is None:
            totals["anon_bytes"] += size
        elif path == "[heap]":
            totals["heap_bytes"] += size
        elif path.startswith("/dev/accel"):
            totals["accel_bytes"] += size
        elif path.startswith("/dev/dri"):
            totals["dri_bytes"] += size
        elif ".gguf" in path.lower():
            totals["file_gguf_bytes"] += size
            by_gguf_path[path] = by_gguf_path.get(path, 0) + size
            by_gguf_path_rss[path] = by_gguf_path_rss.get(path, 0) + rss
        elif path.startswith("/"):
            totals["file_other_bytes"] += size
        else:
            totals["anon_bytes"] += size
        entry = None

    for raw in lines:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        if _SMAPS_HEADER_RE.match(line):
            flush()
            fields = line.split(None, 5)
            entry = {
                "path": fields[5].strip() if len(fields) > 5 else None,
                "size": 0,
                "rss": 0,
                "pss": 0,
                "locked": 0,
            }
            continue
        if entry is None:
            continue
        key, _, rest = line.strip().partition(":")
        if key in ("Size", "Rss", "Pss", "Locked"):
            entry[key.lower()] = _bytes_from_kb_token(rest)

    flush()

    totals["by_gguf_path"] = dict(sorted(by_gguf_path.items()))
    totals["by_gguf_path_rss"] = dict(sorted(by_gguf_path_rss.items()))
    return totals


def parse_proc_stat_faults(text: str) -> tuple[int, int]:
    """Return ``(minflt, majflt)`` from ``/proc/PID/stat``.

    ``comm`` (field 2) is arbitrary bytes in parentheses and may itself contain
    spaces and ``)`` characters, so the field boundary is the **last** ``)``
    followed by ``" "``.  Fields are 1-based proc(5) numbering: ``state`` is
    field 3, so ``minflt`` (field 10) is token 7 and ``majflt`` (field 12) is
    token 9 of the remainder.
    """
    end = text.rfind(")")
    if end < 0:
        raise ValueError("malformed /proc/PID/stat: no ')' closing comm")
    fields = text[end + 1:].split()
    if len(fields) < 10:
        raise ValueError(f"malformed /proc/PID/stat: only {len(fields)} fields after comm")
    return int(fields[7]), int(fields[9])


def parse_proc_io(text: str) -> dict[str, int]:
    """Parse ``/proc/PID/io``; always returns ``read_bytes`` (0 if absent)."""
    out = {"rchar": 0, "wchar": 0, "read_bytes": 0, "write_bytes": 0}
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if not key or not value.strip():
            continue
        try:
            out[key] = int(value.strip())
        except ValueError:
            continue
    return out


def parse_meminfo(text: str) -> dict[str, int]:
    """Extract plan section 5 fields from ``/proc/meminfo``, in bytes."""
    out = {key: 0 for key in _MEMINFO_KEYS}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        key = key.strip()
        if key in out:
            out[key] = _bytes_from_kb_token(rest)
    return out


def parse_fdinfo_drm(texts: Iterable[str]) -> dict[str, dict[str, int]]:
    """Sum every ``drm-memory-*`` / ``drm-resident-*`` / ``drm-total-*`` line.

    ``texts`` is one entry per ``/proc/PID/fdinfo/*`` file; the amdgpu driver
    reports one set per DRM client.  Values carry a binary or decimal unit
    suffix (``KiB``, ``MiB``, ``GiB``, ``B``), which is honoured.
    """
    groups: dict[str, dict[str, int]] = {"memory": {}, "resident": {}, "total": {}}
    for text in texts:
        for line in text.splitlines():
            match = _DRM_LINE_RE.match(line.strip())
            if match is None:
                continue
            group, kind, value, unit = match.groups()
            bucket = groups[group]
            bucket[kind] = bucket.get(kind, 0) + int(value) * _UNIT_BYTES.get(unit or "B", 1)
    return {name: dict(sorted(values.items())) for name, values in groups.items()}


def parse_psi_memory(text: str) -> dict[str, dict[str, float | int]]:
    """Parse ``/proc/pressure/memory`` (``some`` and ``full``).

    ``avg10``/``avg60``/``avg300`` are percentages, ``total`` is microseconds
    of accumulated stall.
    """
    out: dict[str, dict[str, float | int]] = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        name = parts[0]
        if name not in ("some", "full"):
            continue
        row: dict[str, float | int] = {}
        for pair in parts[1:]:
            key, _, value = pair.partition("=")
            if not key:
                continue
            row[key] = int(value) if key == "total" else float(value)
        out[name] = row
    return out


def parse_cgroup_memory(
    memory_current_text: str,
    memory_swap_current_text: str,
    memory_events_text: str,
) -> dict[str, Any]:
    """Parse cgroup v2 ``memory.current``, ``memory.swap.current``, ``memory.events``.

    ``memory.events`` is counter lines (``oom``, ``oom_kill``, ``high``, ``max``,
    ``low``, and on newer kernels ``oom_group_kill``); every key present is kept,
    and the five plan keys default to 0.
    """
    events = {key: 0 for key in _CGROUP_EVENT_KEYS}
    for line in memory_events_text.splitlines():
        key, _, value = line.partition(" ")
        key = key.strip()
        if key:
            try:
                events[key] = int(value.strip())
            except ValueError:
                continue
    return {
        "current_bytes": _first_int(memory_current_text),
        "swap_current_bytes": _first_int(memory_swap_current_text),
        "events": dict(sorted(events.items())),
    }


def _first_int(text: str) -> int:
    parts = text.split()
    if not parts:
        return 0
    try:
        return int(parts[0])
    except ValueError:
        return 0


def parse_sysfs_mem_info(text: str) -> int:
    """Parse an amdgpu ``mem_info_*`` counter (hex ``0x...`` or decimal bytes)."""
    token = text.strip().split()[0] if text.strip() else ""
    if not token:
        return 0
    if token.lower().startswith("0x"):
        return int(token, 16)
    try:
        return int(token)
    except ValueError:
        return _bytes_from_kb_token(token, default_unit="B")


# --------------------------------------------------------------------------- #
# sampling
# --------------------------------------------------------------------------- #


def _read_fdinfo_texts(fdinfo_dir: Path) -> Iterator[str] | None:
    try:
        entries = sorted(fdinfo_dir.iterdir())
    except OSError:
        return None

    def gen() -> Iterator[str]:
        for entry in entries:
            try:
                yield entry.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

    return gen()


def _read_sysfs_gpu(sysfs_root: Path) -> dict[str, int]:
    drm_root = sysfs_root / "class" / "drm"
    gtt_bytes = 0
    vram_bytes = 0
    cards = 0
    for path in sorted(drm_root.glob("card*/device/mem_info_gtt_used")):
        text = _read_text(path)
        if text is None:
            continue
        gtt_bytes += parse_sysfs_mem_info(text)
        cards += 1
        vram_text = _read_text(path.with_name("mem_info_vram_used"))
        if vram_text is not None:
            vram_bytes += parse_sysfs_mem_info(vram_text)
    return {"gtt_used_bytes": gtt_bytes, "vram_used_bytes": vram_bytes, "cards": cards}


def compute_deltas(
    prev: dict[str, Any] | None,
    cur: dict[str, Any],
    dt_s: float,
) -> dict[str, float | int]:
    """Per-sample counter deltas and the two plan rates.

    Counters are monotonic except when the kernel resets them; a negative delta
    is clamped to 0 so a counter wrap never looks like negative I/O.  With no
    previous sample (``prev is None``) every delta is 0 and both rates are 0.0.
    """

    def pick(sample: dict[str, Any] | None, section: str, key: str) -> int:
        if not sample:
            return 0
        block = sample.get(section)
        if not isinstance(block, dict):
            return 0
        return int(block.get(key, 0) or 0)

    dt = float(dt_s) if dt_s and dt_s > 0 else 0.0
    if prev is None:
        return {
            "dt_s": 0.0,
            "minflt_delta": 0,
            "majflt_delta": 0,
            "read_bytes_delta": 0,
            "majflt_per_s": 0.0,
            "read_mib_per_s": 0.0,
        }

    minflt_delta = max(0, pick(cur, "proc_stat", "minflt") - pick(prev, "proc_stat", "minflt"))
    majflt_delta = max(0, pick(cur, "proc_stat", "majflt") - pick(prev, "proc_stat", "majflt"))
    read_delta = max(0, pick(cur, "proc_io", "read_bytes") - pick(prev, "proc_io", "read_bytes"))

    return {
        "dt_s": round(dt, 6),
        "minflt_delta": minflt_delta,
        "majflt_delta": majflt_delta,
        "read_bytes_delta": read_delta,
        "majflt_per_s": (majflt_delta / dt) if dt else 0.0,
        "read_mib_per_s": (read_delta / MIB / dt) if dt else 0.0,
    }


def sample_process(
    pid: int,
    *,
    prev: dict[str, Any] | None = None,
    elapsed: float = 0.0,
    cgroup: Path | None = None,
    proc_root: Path = Path("/proc"),
    sysfs_root: Path = Path("/sys"),
) -> dict[str, Any] | None:
    """Take one census sample of ``pid``; ``None`` when the process has exited.

    ``/proc/PID/stat`` is read first and is the liveness test: if it cannot be
    read the process is gone and the caller finishes its partial report.  Every
    other source is optional, so a process that exits mid-sample still yields a
    sample with the sections it could read.
    """
    proc_pid = proc_root / str(pid)

    stat_text = _read_text(proc_pid / "stat")
    if stat_text is None:
        return None
    minflt, majflt = parse_proc_stat_faults(stat_text)

    sample: dict[str, Any] = {
        "t": round(float(elapsed), 6),
        "proc_stat": {"minflt": minflt, "majflt": majflt},
        "smaps": None,
        "proc_io": None,
        "meminfo": None,
        "sysfs": None,
        "fdinfo_drm": None,
        "psi_memory": None,
        "cgroup": None,
    }

    smaps_path = proc_pid / "smaps"
    try:
        with smaps_path.open("r", encoding="utf-8", errors="replace") as handle:
            sample["smaps"] = parse_smaps(handle)
    except OSError:
        pass

    io_text = _read_text(proc_pid / "io")
    if io_text is not None:
        sample["proc_io"] = parse_proc_io(io_text)

    meminfo_text = _read_text(proc_root / "meminfo")
    if meminfo_text is not None:
        sample["meminfo"] = parse_meminfo(meminfo_text)

    fdinfo_texts = _read_fdinfo_texts(proc_pid / "fdinfo")
    if fdinfo_texts is not None:
        sample["fdinfo_drm"] = parse_fdinfo_drm(fdinfo_texts)

    psi_text = _read_text(proc_root / "pressure" / "memory")
    if psi_text is not None:
        sample["psi_memory"] = parse_psi_memory(psi_text)

    sample["sysfs"] = _read_sysfs_gpu(sysfs_root)

    if cgroup is not None:
        current = _read_text(cgroup / "memory.current")
        swap = _read_text(cgroup / "memory.swap.current")
        events = _read_text(cgroup / "memory.events")
        if current is not None or swap is not None or events is not None:
            sample["cgroup"] = parse_cgroup_memory(
                current or "",
                swap or "",
                events or "",
            )

    sample["deltas"] = compute_deltas(
        prev,
        sample,
        elapsed - float(prev["t"]) if prev else 0.0,
    )
    return sample


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #


def _flatten(node: dict[str, Any], prefix: str, out: dict[str, float | int]) -> None:
    for key, value in node.items():
        path = f"{prefix}.{key}" if prefix else key
        if path in _SKIP_FLATTEN:
            continue
        if isinstance(value, dict):
            _flatten(value, path, out)
        elif isinstance(value, bool) or value is None:
            continue
        elif isinstance(value, (int, float)):
            out[path] = value


def flatten_sample(sample: dict[str, Any]) -> dict[str, float | int]:
    """Flatten one sample to ``section.key`` numeric leaves (path dicts skipped).

    A constant, ordered key set is what makes ``min``/``max``/``last`` in the
    report comparable across samples; the per-GGUF-path dicts vary with the
    mapping set, so they are reported per sample and in ``pools`` instead.
    """
    out: dict[str, float | int] = {}
    _flatten(sample, "", out)
    return out


def _pools(last: dict[str, Any] | None) -> dict[str, Any]:
    smaps = (last or {}).get("smaps") or {}
    meminfo = (last or {}).get("meminfo") or {}
    sysfs = (last or {}).get("sysfs") or {}
    drm = (last or {}).get("fdinfo_drm") or {}
    psi = (last or {}).get("psi_memory") or {}
    cgroup = (last or {}).get("cgroup") or {}
    psi_some = psi.get("some") or {}
    psi_full = psi.get("full") or {}
    return {
        "smaps_anon_bytes": smaps.get("anon_bytes"),
        "smaps_heap_bytes": smaps.get("heap_bytes"),
        "smaps_file_gguf_bytes": smaps.get("file_gguf_bytes"),
        "smaps_file_other_bytes": smaps.get("file_other_bytes"),
        "smaps_accel_bytes": smaps.get("accel_bytes"),
        "smaps_dri_bytes": smaps.get("dri_bytes"),
        "smaps_locked_bytes": smaps.get("locked_bytes"),
        "smaps_rss_bytes": smaps.get("rss_bytes"),
        "smaps_pss_bytes": smaps.get("pss_bytes"),
        "smaps_mapped_bytes": smaps.get("size_bytes"),
        "gguf_by_path": smaps.get("by_gguf_path") or {},
        "gguf_rss_by_path": smaps.get("by_gguf_path_rss") or {},
        "gtt_used_bytes": sysfs.get("gtt_used_bytes"),
        "vram_used_bytes": sysfs.get("vram_used_bytes"),
        "drm_memory_bytes": drm.get("memory") or {},
        "drm_resident_bytes": drm.get("resident") or {},
        "drm_total_bytes": drm.get("total") or {},
        "cgroup_current_bytes": cgroup.get("current_bytes"),
        "cgroup_swap_current_bytes": cgroup.get("swap_current_bytes"),
        "cgroup_events": cgroup.get("events") or {},
        "mem_available_bytes": meminfo.get("MemAvailable"),
        "meminfo_cached_bytes": meminfo.get("Cached"),
        "meminfo_anon_pages_bytes": meminfo.get("AnonPages"),
        "meminfo_unevictable_bytes": meminfo.get("Unevictable"),
        "meminfo_mlocked_bytes": meminfo.get("Mlocked"),
        "meminfo_swap_free_bytes": meminfo.get("SwapFree"),
        "psi_some_avg10": psi_some.get("avg10"),
        "psi_full_avg10": psi_full.get("avg10"),
        "plan_1_2": _plan_rows(smaps, meminfo, sysfs, drm),
    }


def _plan_rows(
    smaps: dict[str, Any],
    meminfo: dict[str, Any],
    sysfs: dict[str, Any],
    drm: dict[str, Any],
) -> dict[str, Any]:
    """Map measured counters onto the section 1.2 ledger rows.

    The rows the census cannot see directly are ``None`` rather than a guess:

    * ``vulkan_weights_bytes`` -- GTT is process-visible only through
      ``mem_info_gtt_used`` (whole-GPU) and the process' ``drm-memory-gtt``; the
      Vulkan weight bytes alone need ``vulkaninfo``/WP-Q6.
    * ``xdna_staging_bytes`` -- needs the gated WP-M2 stats JSON.
    * ``library_bytes`` -- ``.so``/XRT pages are inside ``file_other_bytes`` and
      not separable by path without a mapping dump.
    * ``host_layer_pinned_anon_bytes`` -- pinned userptr buffers do not carry a
      pathname of their own; only their byte total is visible, as
      ``locked_bytes_total``.  ``xdna_accel_map_bytes`` is the ``/dev/accel``
      mapping size, which is the BO doorbell/metadata window, not the weights.

    ``token_embedding_bytes`` and ``ple_lazy_bytes`` are the GGUF mapping group,
    reported both mapped and resident because the PLE is lazy: its mapped size
    is the 10.73 GiB on disk and only touched rows are resident.
    """
    gguf_mapped = smaps.get("file_gguf_bytes")
    gguf_resident = smaps.get("by_gguf_path_rss")
    resident_total = sum(gguf_resident.values()) if isinstance(gguf_resident, dict) else None
    drm_memory = drm.get("memory") or {}
    return {
        "vulkan_weights_gtt_bytes": drm_memory.get("gtt"),
        "host_layer_pinned_anon_bytes": None,
        "xdna_accel_map_bytes": smaps.get("accel_bytes"),
        "locked_bytes_total": smaps.get("locked_bytes"),
        "cpu_mapped_gguf_bytes": gguf_mapped,
        "cpu_mapped_gguf_resident_bytes": resident_total,
        "kv_and_state_anon_bytes": smaps.get("anon_bytes"),
        "compute_dri_bytes": smaps.get("dri_bytes"),
        "xdna_staging_bytes": None,
        "library_bytes": None,
        "process_rss_bytes": smaps.get("rss_bytes"),
        "system_unevictable_bytes": meminfo.get("Unevictable"),
        "system_mlocked_bytes": meminfo.get("Mlocked"),
        "gpu_gtt_used_bytes": sysfs.get("gtt_used_bytes"),
        "gpu_vram_used_bytes": sysfs.get("vram_used_bytes"),
    }


def _run_rates(flats: list[dict[str, float | int]], duration_s: float) -> dict[str, float | int]:
    """Whole-run rates from the first sample to the last.

    Per-sample ``deltas`` are the instantaneous view; these are the averages WP-M3b
    records per run.  A run with fewer than two samples has no span and reports 0.
    """
    if len(flats) < 2 or duration_s <= 0:
        return {
            "minflt": 0,
            "majflt": 0,
            "read_bytes": 0,
            "majflt_per_s": 0.0,
            "read_mib_per_s": 0.0,
        }
    first, last = flats[0], flats[-1]

    def span(key: str) -> int:
        return max(0, int(last.get(key, 0)) - int(first.get(key, 0)))

    majflt = span("proc_stat.majflt")
    read_bytes = span("proc_io.read_bytes")
    return {
        "minflt": span("proc_stat.minflt"),
        "majflt": majflt,
        "read_bytes": read_bytes,
        "majflt_per_s": majflt / duration_s,
        "read_mib_per_s": read_bytes / MIB / duration_s,
    }


def summarize(
    samples: list[dict[str, Any]],
    *,
    pid: int,
    interval_s: float,
    started_at_unix: float,
    finished_at_unix: float,
    pid_exited: bool,
    reason: str | None = None,
) -> dict[str, Any]:
    """Fold samples into the report: ``min``/``max``/``last`` + ``pools``."""
    flats = [flatten_sample(sample) for sample in samples]
    keys = sorted({key for flat in flats for key in flat})

    minimum: dict[str, float | int] = {}
    maximum: dict[str, float | int] = {}
    for key in keys:
        values = [flat[key] for flat in flats if key in flat]
        if not values:
            continue
        minimum[key] = min(values)
        maximum[key] = max(values)

    last = dict(flats[-1]) if flats else {}
    duration_s = float(finished_at_unix - started_at_unix)

    return {
        "pid": int(pid),
        "interval_s": float(interval_s),
        "count": len(samples),
        "started_at_unix": round(float(started_at_unix), 3),
        "finished_at_unix": round(float(finished_at_unix), 3),
        "duration_s": round(duration_s, 6),
        "pid_exited": bool(pid_exited),
        "reason": reason,
        "min": minimum,
        "max": maximum,
        "last": last,
        "rates": _run_rates(flats, duration_s),
        "pools": _pools(samples[-1] if samples else None),
        "samples": samples,
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Capture a memory census of a running process: smaps pools, page-fault "
            "and read-byte deltas, system meminfo/pressure, DRM/GTT counters, and "
            "an optional cgroup v2 memory controller. Writes JSON only."
        )
    )
    parser.add_argument("--pid", type=int, required=True, help="Target process id.")
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between samples (default: 1.0).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=0,
        help="Stop after N samples; 0 samples until the process exits (default: 0).",
    )
    parser.add_argument(
        "--cgroup",
        type=Path,
        default=None,
        help="cgroup v2 directory containing memory.current/memory.events.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Destination JSON file; writes to stdout when omitted.",
    )
    return parser


def _run(
    args: argparse.Namespace,
    *,
    proc_root: Path = Path("/proc"),
    sysfs_root: Path = Path("/sys"),
) -> dict[str, Any]:
    interval = float(args.interval)
    if interval < 0:
        raise ValueError(f"--interval must be >= 0, got {interval!r}")
    if args.count < 0:
        raise ValueError(f"--count must be >= 0, got {args.count!r}")
    if args.count == 0 and interval <= 0:
        raise ValueError("--interval must be > 0 when sampling until the process exits")

    started_at = time.time()
    began = time.monotonic()
    samples: list[dict[str, Any]] = []
    prev: dict[str, Any] | None = None
    pid_exited = False
    reason: str | None = None

    try:
        while args.count == 0 or len(samples) < args.count:
            sample = sample_process(
                args.pid,
                prev=prev,
                elapsed=time.monotonic() - began,
                cgroup=args.cgroup,
                proc_root=proc_root,
                sysfs_root=sysfs_root,
            )
            if sample is None:
                pid_exited = True
                reason = f"pid {args.pid} exited"
                break
            samples.append(sample)
            prev = sample
            if args.count and len(samples) >= args.count:
                break
            time.sleep(interval)
    except KeyboardInterrupt:
        reason = "interrupted"

    finished_at = time.time()
    payload = summarize(
        samples,
        pid=args.pid,
        interval_s=interval,
        started_at_unix=started_at,
        finished_at_unix=finished_at,
        pid_exited=pid_exited,
        reason=reason,
    )
    if not samples and pid_exited:
        payload["reason"] = reason or f"pid {args.pid} exited before the first sample"
    return payload


def main(
    argv: list[str] | None = None,
    *,
    proc_root: Path = Path("/proc"),
    sysfs_root: Path = Path("/sys"),
) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        payload = _run(args, proc_root=proc_root, sysfs_root=sysfs_root)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.out is None:
        sys.stdout.write(text)
        return 0
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    except OSError as exc:
        print(f"error: cannot write {args.out}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
