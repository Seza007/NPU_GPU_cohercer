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
