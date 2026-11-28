"""Read-only parsers for the Phase 0 exit test (Python stdlib only).

``verify.sh`` captures the output of read-only commands (``vulkaninfo``,
``swapon --show --bytes``, ``/proc/cmdline``, ``systemctl show``) into files and
then calls this module. Every subcommand prints one ``PASS``/``FAIL`` line per
item and exits 0 only when every item in that subcommand passes.

Run from the project root:

    python3 -m setup.checks vulkaninfo FILE
    python3 -m setup.checks swapon FILE
    python3 -m setup.checks cmdline FILE
    python3 -m setup.checks slice FILE
    python3 -m setup.checks memlock FILE

A FILE of ``-`` reads standard input.
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

GiB = 1024 ** 3

_UNITS = {
    "": 1,
    "B": 1,
    "K": 1024,
    "KB": 1024,
    "KIB": 1024,
    "M": 1024 ** 2,
    "MB": 1024 ** 2,
    "MIB": 1024 ** 2,
    "G": 1024 ** 3,
    "GB": 1024 ** 3,
    "GIB": 1024 ** 3,
    "T": 1024 ** 4,
    "TB": 1024 ** 4,
    "TIB": 1024 ** 4,
    "P": 1024 ** 5,
    "PB": 1024 ** 5,
    "PIB": 1024 ** 5,
}

_SIZE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)?$")
_HEAP_HEADER_RE = re.compile(r"^\s*memoryHeaps\[(\d+)\]:\s*$")
_HEAP_SIZE_RE = re.compile(r"\bsize\s*=\s*([0-9]+)")
_GPU_HEADER_RE = re.compile(r"^\s*(GPU\d+)\s*:\s*$")
_KV_LINE_RE = re.compile(r"^\s*([A-Za-z0-9_]+)\s*=\s*(.+?)\s*$")


def parse_size(token: str) -> int:
    """Convert a human or numeric size token to bytes.

    Accepts values like ``8589934592``, ``8G``, ``512M`` and ``1.5GiB``.
    """
    text = token.strip()
    if text.lower() in {"infinity", "unlimited", "max"}:
        raise ValueError(f"not a finite size: {token!r}")
    match = _SIZE_RE.match(text)
    if not match:
        raise ValueError(f"cannot parse size {token!r}")
    number = float(match.group(1))
    unit = (match.group(2) or "").upper()
    if unit not in _UNITS:
        raise ValueError(f"unknown size unit {unit!r}")
    return int(number * _UNITS[unit])


def parse_vulkaninfo(text: str) -> list[int]:
    """Return the byte size of each ``memoryHeaps[N]`` entry in vulkaninfo text."""
    sizes: list[int] = []
    looking = False
    for line in text.splitlines():
        if _HEAP_HEADER_RE.match(line):
            looking = True
            continue
        if not looking:
            continue
        match = _HEAP_SIZE_RE.search(line)
        if match:
            sizes.append(int(match.group(1)))
            looking = False
        elif line.strip():
            looking = False
    return sizes


def vulkan_report(text: str, min_gib: float = 19.0) -> dict:
    """Summarise whether the largest Vulkan heap is large enough."""
    heaps = parse_vulkaninfo(text)
    max_bytes = max(heaps) if heaps else 0
    return {
        "heaps": heaps,
        "max_bytes": max_bytes,
        "max_gib": max_bytes / GiB,
        "min_gib": min_gib,
        "ok": bool(heaps) and max_bytes >= int(min_gib * GiB),
    }


def parse_swapon(text: str) -> list[dict]:
    """Parse ``swapon --show`` output (human or ``--bytes`` sizes)."""
    entries: list[dict] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.upper().startswith("NAME"):
            continue
        fields = line.split()
        if len(fields) < 4:
            continue
        try:
            size = parse_size(fields[2])
            used = parse_size(fields[3])
        except ValueError:
            continue
        priority = -1
        if len(fields) >= 5:
            try:
                priority = int(fields[4])
            except ValueError:
                priority = -1
        entries.append(
            {"name": fields[0], "type": fields[1], "size": size,
             "used": used, "priority": priority}
        )
    return entries


def swap_report(
    text: str,
    zram_priority: int = 100,
    disk_priority: int = 10,
    min_disk_gib: float = 7.0,
) -> dict:
    """Check that zram and a disk swapfile are active at the expected priorities."""
    entries = parse_swapon(text)
    zram_names = {entry["name"] for entry in entries if "zram" in entry["name"].lower()}
    zram_entry = next(
        (entry for entry in entries
         if entry["name"] in zram_names and entry["priority"] == zram_priority),
        None,
    )
    disk_entry = next(
        (entry for entry in entries
         if entry["name"] not in zram_names and entry["priority"] == disk_priority),
        None,
    )
    disk_ok = disk_entry is not None and disk_entry["size"] >= int(min_disk_gib * GiB)
    return {
        "entries": entries,
        "zram": zram_entry,
        "disk": disk_entry,
        "zram_ok": zram_entry is not None,
        "disk_ok": disk_ok,
        "ok": zram_entry is not None and disk_ok,
    }


def parse_cmdline(text: str) -> dict[str, str]:
    """Parse ``/proc/cmdline`` into a mapping (a bare flag maps to "")."""
    params: dict[str, str] = {}
    for token in text.split():
        key, sep, value = token.partition("=")
        if key:
            params[key] = value if sep else ""
    return params


def ttm_report(text: str, pages: int = 5242880, vulkan_ok: bool = False) -> dict:
    """Check TTM parameters, allowing an already-large Vulkan heap instead."""
    params = parse_cmdline(text)
    params_ok = (params.get("ttm.pages_limit") == str(pages)
                 and params.get("ttm.page_pool_size") == str(pages))
    status = "pass" if params_ok else "warn" if vulkan_ok else "fail"
    return {
        "params": params,
        "pages_limit": params.get("ttm.pages_limit"),
        "page_pool_size": params.get("ttm.page_pool_size"),
        "expected": pages,
        "params_ok": params_ok,
        "status": status,
        "ok": status != "fail",
    }


def parse_systemctl_show(text: str) -> dict[str, str]:
    """Parse ``systemctl show -p NAME``-style ``Key=Value`` output."""
    values: dict[str, str] = {}
    current: str | None = None
    for raw in text.splitlines():
        if not raw:
            continue
        if raw[0] in " \t":
            if current is not None:
                values[current] += "\n" + raw.strip()
            continue
        key, sep, value = raw.partition("=")
        if not sep:
            continue
        current = key.strip()
        values[current] = value.strip()
    return values


def _memory_bytes(value: str | None) -> int | None:
    if value is None:
        return None
    value = value.strip()
    if not value or value.lower() in {"infinity", "max"}:
        return None
    try:
        return parse_size(value)
    except ValueError:
        return None


def slice_report(text: str, max_gib: float = 5.0, high_gib: float = 4.5) -> dict:
    """Check the user slice caps from ``systemctl show user-UID.slice``."""
    values = parse_systemctl_show(text)
    maximum = _memory_bytes(values.get("MemoryMax"))
    high = _memory_bytes(values.get("MemoryHigh"))
    max_ok = maximum is not None and maximum <= int(max_gib * GiB)
    high_ok = high is None or high <= int(high_gib * GiB)
    return {
        "values": values,
        "memory_max": maximum,
        "memory_high": high,
        "max_ok": max_ok,
        "high_ok": high_ok,
        "ok": max_ok and high_ok,
    }


def parse_proc_limits(text: str) -> dict[str, tuple[str, str]]:
    """Return ``{limit name: (soft, hard)}`` for ``/proc/self/limits`` text."""
    limits: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        if "Max locked memory" not in line:
            continue
        fields = line.replace("Max locked memory", "", 1).split()
        if len(fields) >= 2:
            limits["Max locked memory"] = (fields[0], fields[1])
    return limits


def _memlock_value_ok(value: str, min_gib: float) -> bool:
    if value == "unlimited":
        return True
    return value.isdigit() and int(value) * 1024 >= int(min_gib * GiB)


def memlock_report(text: str, min_gib: float = 1.0) -> dict:
    """Check that ``Max locked memory`` is unlimited (or at least ``min_gib``)."""
    limits = parse_proc_limits(text)
    soft, hard = limits.get("Max locked memory", ("", ""))
    return {
        "soft": soft,
        "hard": hard,
        "min_gib": min_gib,
        "ok": bool(soft) and _memlock_value_ok(soft, min_gib) and _memlock_value_ok(hard, min_gib),
    }


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8", errors="replace")


def _line(ok: bool, name: str, detail: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")


def _gib(value: int | None) -> str:
    return "unset" if value is None else f"{value / GiB:.2f} GiB"


def cmd_vulkaninfo(args: argparse.Namespace) -> int:
    report = vulkan_report(_read(args.file), args.min_gib)
    if report["heaps"]:
        detail = (
            f"{len(report['heaps'])} heap(s), max {report['max_gib']:.2f} GiB "
            f"({report['max_bytes']} bytes), need >= {args.min_gib:.2f} GiB"
        )
    else:
        detail = "no memoryHeaps[].size entries in vulkaninfo output"
    _line(report["ok"], "vulkan_heap", detail)
    return 0 if report["ok"] else 1


def cmd_swapon(args: argparse.Namespace) -> int:
    report = swap_report(
        _read(args.file), args.zram_priority, args.disk_priority, args.min_disk_gib
    )
    zram = report["zram"]
    zram_detail = (
        f"not found (need zram at priority {args.zram_priority})"
        if zram is None else f"{zram['name']} priority {zram['priority']}"
    )
    _line(report["zram_ok"], "zram_swap", zram_detail)

    disk = report["disk"]
    if disk is None:
        disk_detail = f"no swap at priority {args.disk_priority}"
    else:
        disk_detail = (
            f"{disk['name']} {disk['size'] / GiB:.2f} GiB priority {disk['priority']}, "
            f"need >= {args.min_disk_gib:.1f} GiB"
        )
    _line(report["disk_ok"], "disk_swap", disk_detail)
    return 0 if report["ok"] else 1


def cmd_cmdline(args: argparse.Namespace) -> int:
    vulkan_ok = False
    if args.vulkan_file:
        vulkan_ok = vulkan_report(_read(args.vulkan_file), args.min_gib)["ok"]
    report = ttm_report(_read(args.file), args.pages, vulkan_ok=vulkan_ok)
    limit = report["pages_limit"] if report["pages_limit"] is not None else "unset"
    pool = report["page_pool_size"] if report["page_pool_size"] is not None else "unset"
    detail = (
        f"ttm.pages_limit={limit} ttm.page_pool_size={pool} "
        f"(expected both {args.pages}, ~20 GiB GTT)"
    )
    if report["status"] == "warn":
        print(f"WARN ttm_cmdline: parameters absent; Vulkan heap already meets >= {args.min_gib:.2f} GiB")
    else:
        _line(report["params_ok"], "ttm_cmdline", detail)
    return 0 if report["ok"] else 1


def cmd_slice(args: argparse.Namespace) -> int:
    report = slice_report(_read(args.file), args.max_gib, args.high_gib)
    _line(
        report["max_ok"],
        "slice_memory_max",
        f"MemoryMax={_gib(report['memory_max'])} (limit {args.max_gib:.1f} GiB)",
    )
    if report["memory_high"] is not None:
        _line(
            report["high_ok"],
            "slice_memory_high",
            f"MemoryHigh={_gib(report['memory_high'])} (limit {args.high_gib:.1f} GiB)",
        )
    return 0 if report["ok"] else 1


def cmd_memlock(args: argparse.Namespace) -> int:
    report = memlock_report(_read(args.file), args.min_gib)
    soft = report["soft"] if report["soft"] else "unset"
    hard = report["hard"] if report["hard"] else "unset"
    _line(
        report["ok"],
        "memlock",
        f"soft={soft} hard={hard} (need unlimited or >= {args.min_gib:.1f} GiB)",
    )
    return 0 if report["ok"] else 1


def _parse_int_or_hex(raw: str) -> int | None:
    token = raw.strip().split()[0] if raw.strip() else ""
    if not token:
        return None
    try:
        return int(token, 0)
    except ValueError:
        return None


def parse_vulkaninfo_by_device(text: str) -> dict[str, dict]:
    """Parse ``vulkaninfo`` output per ``GPU<n>`` block."""
    devices: dict[str, dict] = {}
    current_id: str | None = None
    looking_heap = False

    for line in text.splitlines():
        gpu_match = _GPU_HEADER_RE.match(line)
        if gpu_match:
            current_id = gpu_match.group(1)
            devices[current_id] = {
                "deviceName": None,
                "driverName": None,
                "apiVersion": None,
                "deviceType": None,
                "maxMemoryAllocationSize": None,
                "maxBufferSize": None,
                "heaps": [],
                "max_heap_bytes": 0,
            }
            looking_heap = False
            continue

        if current_id is None:
            continue

        dev = devices[current_id]
        if _HEAP_HEADER_RE.match(line):
            looking_heap = True
            continue
        if looking_heap:
            heap_match = _HEAP_SIZE_RE.search(line)
            if heap_match:
                size_bytes = int(heap_match.group(1))
                dev["heaps"].append(size_bytes)
                if size_bytes > dev["max_heap_bytes"]:
                    dev["max_heap_bytes"] = size_bytes
                looking_heap = False
                continue
            if line.strip():
                looking_heap = False

        kv_match = _KV_LINE_RE.match(line)
        if not kv_match:
            continue
        key, value = kv_match.group(1), kv_match.group(2).strip()
        if key in {"deviceName", "driverName", "apiVersion", "deviceType"}:
            if dev[key] is None:
                dev[key] = value
        elif key in {"maxMemoryAllocationSize", "maxBufferSize"}:
            if dev[key] is None:
                dev[key] = _parse_int_or_hex(value)

    return devices


def _is_llvmpipe_device(info: dict) -> bool:
    driver = (info.get("driverName") or "").lower()
    name = (info.get("deviceName") or "").lower()
    dtype = (info.get("deviceType") or "").upper()
    return "llvmpipe" in driver or "llvmpipe" in name or dtype == "PHYSICAL_DEVICE_TYPE_CPU"


def _is_amd_igpu_device(info: dict) -> bool:
    if _is_llvmpipe_device(info):
        return False
    driver = (info.get("driverName") or "").lower()
    name = (info.get("deviceName") or "").lower()
    dtype = (info.get("deviceType") or "").upper()
    return (
        "radv" in driver
        or "krackan" in name
        or "radeon" in name
        or "860m" in name
        or "amd" in name
        or dtype == "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU"
    )


def check_vulkan_gpu0(
    text: str,
    min_alloc_gib: float = 3.5,
    min_buffer_gib: float = 3.5,
) -> dict:
    """Select AMD integrated GPU0 from ``vulkaninfo`` and reject ``llvmpipe``."""
    devices = parse_vulkaninfo_by_device(text)
    llvmpipe_present = any(_is_llvmpipe_device(info) for info in devices.values())

    if not devices:
        return {
            "ok": False,
            "gpu_id": None,
            "device_name": None,
            "driver_name": None,
            "device_type": None,
            "api_version": None,
            "max_buffer_bytes": None,
            "max_alloc_bytes": None,
            "max_buffer_gib": 0.0,
            "max_alloc_gib": 0.0,
            "max_heap_gib": 0.0,
            "llvmpipe_present": False,
            "error": "no GPU<n> device blocks found in vulkaninfo output",
        }

    selected_id: str | None = None
    selected: dict | None = None
    for gpu_id, info in devices.items():
        if _is_amd_igpu_device(info):
            selected_id = gpu_id
            selected = info
            break

    if selected is None:
        err = (
            "only llvmpipe CPU software device found; AMD RADV integrated GPU missing"
            if llvmpipe_present
            else "no AMD RADV / integrated GPU device found in vulkaninfo output"
        )
        return {
            "ok": False,
            "gpu_id": None,
            "device_name": None,
            "driver_name": None,
            "device_type": None,
            "api_version": None,
            "max_buffer_bytes": None,
            "max_alloc_bytes": None,
            "max_buffer_gib": 0.0,
            "max_alloc_gib": 0.0,
            "max_heap_gib": 0.0,
            "llvmpipe_present": llvmpipe_present,
            "error": err,
        }

    alloc_bytes = selected.get("maxMemoryAllocationSize")
    buf_bytes = selected.get("maxBufferSize")
    max_alloc_gib = (alloc_bytes / GiB) if alloc_bytes is not None else 0.0
    max_buffer_gib = (buf_bytes / GiB) if buf_bytes is not None else 0.0
    max_heap_gib = selected.get("max_heap_bytes", 0) / GiB

    errors: list[str] = []
    if alloc_bytes is not None and max_alloc_gib < min_alloc_gib:
        errors.append(
            f"maxMemoryAllocationSize {max_alloc_gib:.2f} GiB < {min_alloc_gib:.2f} GiB"
        )
    if buf_bytes is not None and max_buffer_gib < min_buffer_gib:
        errors.append(
            f"maxBufferSize {max_buffer_gib:.2f} GiB < {min_buffer_gib:.2f} GiB"
        )

    return {
        "ok": not errors,
        "gpu_id": selected_id,
        "device_name": selected.get("deviceName"),
        "driver_name": selected.get("driverName"),
        "device_type": selected.get("deviceType"),
        "api_version": selected.get("apiVersion"),
        "max_buffer_bytes": buf_bytes,
        "max_alloc_bytes": alloc_bytes,
        "max_buffer_gib": max_buffer_gib,
        "max_alloc_gib": max_alloc_gib,
        "max_heap_gib": max_heap_gib,
        "llvmpipe_present": llvmpipe_present,
        "error": "; ".join(errors) if errors else None,
    }


def check_sysfs_gtt(
    total_bytes: int,
    used_bytes: int,
    min_total_gib: float = 14.0,
) -> dict:
    """Validate sysfs GTT total and used capacity in bytes."""
    if total_bytes < 0 or used_bytes < 0:
        return {
            "ok": False,
            "total_bytes": total_bytes,
            "used_bytes": used_bytes,
            "free_bytes": 0,
            "total_gib": total_bytes / GiB,
            "used_gib": used_bytes / GiB,
            "free_gib": 0.0,
            "min_total_gib": min_total_gib,
            "error": "GTT byte counts must be non-negative",
        }
    free_bytes = max(0, total_bytes - used_bytes)
    total_gib = total_bytes / GiB
    used_gib = used_bytes / GiB
    free_gib = free_bytes / GiB
    ok = total_bytes >= int(min_total_gib * GiB)
    error = None if ok else f"GTT total {total_gib:.2f} GiB < {min_total_gib:.2f} GiB"
    return {
        "ok": ok,
        "total_bytes": total_bytes,
        "used_bytes": used_bytes,
        "free_bytes": free_bytes,
        "total_gib": total_gib,
        "used_gib": used_gib,
        "free_gib": free_gib,
        "min_total_gib": min_total_gib,
        "error": error,
    }


def read_sysfs_gtt(
    drm_root: str = "/sys/class/drm",
    min_total_gib: float = 14.0,
) -> dict:
    """Read ``mem_info_gtt_total`` and ``mem_info_gtt_used`` under ``drm_root``."""
    root = Path(drm_root)
    if not root.exists():
        return {
            "ok": False,
            "card": None,
            "path": None,
            "total_bytes": 0,
            "used_bytes": 0,
            "free_bytes": 0,
            "total_gib": 0.0,
            "used_gib": 0.0,
            "free_gib": 0.0,
            "min_total_gib": min_total_gib,
            "error": f"drm root does not exist: {drm_root}",
        }

    candidates = sorted(root.glob("card*/device/mem_info_gtt_total"))
    if not candidates:
        return {
            "ok": False,
            "card": None,
            "path": None,
            "total_bytes": 0,
            "used_bytes": 0,
            "free_bytes": 0,
            "total_gib": 0.0,
            "used_gib": 0.0,
            "free_gib": 0.0,
            "min_total_gib": min_total_gib,
            "error": f"no card*/device/mem_info_gtt_total found under {drm_root}",
        }

    total_path = candidates[0]
    used_path = total_path.with_name("mem_info_gtt_used")
    card_name = total_path.parent.parent.name
    try:
        total_bytes = int(total_path.read_text(encoding="utf-8").strip())
        used_bytes = (
            int(used_path.read_text(encoding="utf-8").strip())
            if used_path.exists()
            else 0
        )
    except (OSError, ValueError) as exc:
        return {
            "ok": False,
            "card": card_name,
            "path": str(total_path),
            "total_bytes": 0,
            "used_bytes": 0,
            "free_bytes": 0,
            "total_gib": 0.0,
            "used_gib": 0.0,
            "free_gib": 0.0,
            "min_total_gib": min_total_gib,
            "error": f"failed reading sysfs GTT from {total_path}: {exc}",
        }

    result = check_sysfs_gtt(total_bytes, used_bytes, min_total_gib=min_total_gib)
    result["card"] = card_name
    result["path"] = str(total_path)
    return result


def check_disk_free(free_bytes: int, mode: str = "sequential") -> dict:
    """Enforce Phase 0 disk capacity: >=45 GiB sequential or >=75 GiB concurrent."""
    if mode not in {"sequential", "concurrent"}:
        raise ValueError(f"unknown disk check mode {mode!r}; expected 'sequential' or 'concurrent'")
    min_gib = 45.0 if mode == "sequential" else 75.0
    safety_floor_gib = 10.0
    free_gib = free_bytes / GiB
    safety_floor_ok = free_bytes >= int(safety_floor_gib * GiB)
    ok = safety_floor_ok and free_bytes >= int(min_gib * GiB)
    if not safety_floor_ok:
        error = (
            f"free disk {free_gib:.2f} GiB below {safety_floor_gib:.1f} GiB safety floor "
            f"(and {mode} target >= {min_gib:.1f} GiB)"
        )
    elif not ok:
        error = f"free disk {free_gib:.2f} GiB < {min_gib:.1f} GiB ({mode} mode)"
    else:
        error = None
    return {
        "ok": ok,
        "mode": mode,
        "free_bytes": free_bytes,
        "free_gib": free_gib,
        "min_gib": min_gib,
        "safety_floor_gib": safety_floor_gib,
        "safety_floor_ok": safety_floor_ok,
        "error": error,
    }


def check_inference_slice(
    unit_text: str,
    max_high_gib: float = 16.5,
    max_cap_gib: float = 17.5,
) -> dict:
    """Validate MemoryAccounting=yes, MemoryHigh, and MemoryMax for agent-inference.slice."""
    filtered_lines = []
    for line in unit_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";", "[")):
            continue
        filtered_lines.append(line)
    values = parse_systemctl_show("\n".join(filtered_lines))

    accounting_raw = (values.get("MemoryAccounting") or "").strip().lower()
    accounting_ok = accounting_raw in {"yes", "true", "1", "on"}

    high_bytes = _memory_bytes(values.get("MemoryHigh"))
    max_bytes = _memory_bytes(values.get("MemoryMax"))

    errors: list[str] = []
    if not accounting_ok:
        errors.append("MemoryAccounting=yes is missing or disabled")
    if high_bytes is None or high_bytes <= 0:
        errors.append("MemoryHigh is missing or non-finite")
    elif high_bytes > int(max_high_gib * GiB):
        errors.append(
            f"MemoryHigh={high_bytes / GiB:.2f} GiB exceeds {max_high_gib:.2f} GiB"
        )
    if max_bytes is None or max_bytes <= 0:
        errors.append("MemoryMax is missing or non-finite")
    elif max_bytes > int(max_cap_gib * GiB):
        errors.append(
            f"MemoryMax={max_bytes / GiB:.2f} GiB exceeds {max_cap_gib:.2f} GiB"
        )
    if high_bytes is not None and max_bytes is not None and high_bytes > max_bytes:
        errors.append(
            f"MemoryHigh={high_bytes / GiB:.2f} GiB exceeds MemoryMax={max_bytes / GiB:.2f} GiB"
        )

    return {
        "ok": not errors,
        "memory_accounting": accounting_ok,
        "memory_high_bytes": high_bytes,
        "memory_max_bytes": max_bytes,
        "memory_high_gib": (high_bytes / GiB) if high_bytes is not None else None,
        "memory_max_gib": (max_bytes / GiB) if max_bytes is not None else None,
        "max_high_gib": max_high_gib,
        "max_cap_gib": max_cap_gib,
        "error": "; ".join(errors) if errors else None,
    }


def cmd_vulkaninfo_gpu(args: argparse.Namespace) -> int:
    report = check_vulkan_gpu0(
        _read(args.file),
        min_alloc_gib=args.min_alloc_gib,
        min_buffer_gib=args.min_buffer_gib,
    )
    if report["ok"]:
        detail = (
            f"{report['gpu_id']} {report['device_name']} "
            f"(driver={report['driver_name']}, "
            f"maxAlloc={report['max_alloc_gib']:.2f} GiB, "
            f"maxBuf={report['max_buffer_gib']:.2f} GiB, "
            f"llvmpipe_ignored={report['llvmpipe_present']})"
        )
    else:
        detail = report["error"] or "GPU0 check failed"
    _line(report["ok"], "vulkan_gpu0", detail)
    return 0 if report["ok"] else 1


def cmd_gtt(args: argparse.Namespace) -> int:
    if args.total_bytes is not None:
        report = check_sysfs_gtt(
            args.total_bytes, args.used_bytes, min_total_gib=args.min_total_gib
        )
        source = "explicit"
    else:
        report = read_sysfs_gtt(args.drm_root, min_total_gib=args.min_total_gib)
        source = report.get("card") or args.drm_root
    if report["ok"]:
        detail = (
            f"{source} total={report['total_gib']:.2f} GiB "
            f"used={report['used_gib']:.2f} GiB free={report['free_gib']:.2f} GiB "
            f"(need >= {args.min_total_gib:.2f} GiB)"
        )
    else:
        detail = report["error"] or "sysfs GTT check failed"
    _line(report["ok"], "sysfs_gtt", detail)
    return 0 if report["ok"] else 1


def cmd_disk(args: argparse.Namespace) -> int:
    free_bytes = (
        args.free_bytes
        if args.free_bytes is not None
        else shutil.disk_usage(args.path).free
    )
    report = check_disk_free(free_bytes, mode=args.mode)
    if report["ok"]:
        detail = (
            f"free={report['free_gib']:.2f} GiB "
            f"(mode={report['mode']}, need >= {report['min_gib']:.1f} GiB)"
        )
    else:
        detail = report["error"] or "disk free check failed"
    _line(report["ok"], "disk_free", detail)
    return 0 if report["ok"] else 1


def cmd_inference_slice(args: argparse.Namespace) -> int:
    report = check_inference_slice(
        _read(args.file),
        max_high_gib=args.max_high_gib,
        max_cap_gib=args.max_cap_gib,
    )
    if report["ok"]:
        detail = (
            f"MemoryAccounting=yes MemoryHigh={_gib(report['memory_high_bytes'])} "
            f"MemoryMax={_gib(report['memory_max_bytes'])} "
            f"(limits {args.max_high_gib:.1f}/{args.max_cap_gib:.1f} GiB)"
        )
    else:
        detail = report["error"] or "inference slice check failed"
    _line(report["ok"], "inference_slice", detail)
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python3 -m setup.checks",
        description="Read-only parsers for the Phase 0 exit test.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    vulkan = sub.add_parser("vulkaninfo", help="check the largest Vulkan memory heap")
    vulkan.add_argument("file", help="vulkaninfo output file, or - for stdin")
    vulkan.add_argument("--min-gib", type=float, default=19.0)
    vulkan.set_defaults(func=cmd_vulkaninfo)

    vulkan_gpu = sub.add_parser(
        "vulkaninfo-gpu",
        help="check AMD GPU0 in vulkaninfo while rejecting llvmpipe",
    )
    vulkan_gpu.add_argument("file", help="vulkaninfo output file, or - for stdin")
    vulkan_gpu.add_argument("--min-alloc-gib", type=float, default=3.5)
    vulkan_gpu.add_argument("--min-buffer-gib", type=float, default=3.5)
    vulkan_gpu.set_defaults(func=cmd_vulkaninfo_gpu)

    gtt = sub.add_parser("gtt", help="check sysfs GTT capacity")
    gtt.add_argument("--drm-root", default="/sys/class/drm")
    gtt.add_argument("--min-total-gib", type=float, default=14.0)
    gtt.add_argument("--total-bytes", type=int, default=None)
    gtt.add_argument("--used-bytes", type=int, default=0)
    gtt.set_defaults(func=cmd_gtt)

    disk = sub.add_parser("disk", help="check free disk space for Phase 0/1")
    disk.add_argument("--path", default="/")
    disk.add_argument(
        "--mode", choices=["sequential", "concurrent"], default="sequential"
    )
    disk.add_argument("--free-bytes", type=int, default=None)
    disk.set_defaults(func=cmd_disk)

    inf_slice = sub.add_parser(
        "inference-slice",
        help="validate agent-inference.slice unit or systemctl show output",
    )
    inf_slice.add_argument("file", help="slice unit or systemctl show output, or - for stdin")
    inf_slice.add_argument("--max-high-gib", type=float, default=16.5)
    inf_slice.add_argument("--max-cap-gib", type=float, default=17.5)
    inf_slice.set_defaults(func=cmd_inference_slice)

    swapon = sub.add_parser("swapon", help="check zram and disk swap priorities")
    swapon.add_argument("file", help="swapon --show output file, or - for stdin")
    swapon.add_argument("--zram-priority", type=int, default=100)
    swapon.add_argument("--disk-priority", type=int, default=10)
    swapon.add_argument("--min-disk-gib", type=float, default=7.0)
    swapon.set_defaults(func=cmd_swapon)

    cmdline = sub.add_parser("cmdline", help="check ttm parameters in /proc/cmdline")
    cmdline.add_argument("file", help="/proc/cmdline or a captured copy, or - for stdin")
    cmdline.add_argument("--pages", type=int, default=5242880)
    cmdline.add_argument("--vulkan-file", help="captured vulkaninfo output used to allow a warning")
    cmdline.add_argument("--min-gib", type=float, default=19.0)
    cmdline.set_defaults(func=cmd_cmdline)

    slice_parser = sub.add_parser("slice", help="check the user slice memory caps")
    slice_parser.add_argument("file", help="systemctl show output file, or - for stdin")
    slice_parser.add_argument("--max-gib", type=float, default=5.0)
    slice_parser.add_argument("--high-gib", type=float, default=4.5)
    slice_parser.set_defaults(func=cmd_slice)

    memlock = sub.add_parser("memlock", help="check Max locked memory limits")
    memlock.add_argument("file", help="/proc/self/limits or a copy, or - for stdin")
    memlock.add_argument("--min-gib", type=float, default=1.0)
    memlock.set_defaults(func=cmd_memlock)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
