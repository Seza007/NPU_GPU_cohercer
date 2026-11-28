#!/usr/bin/env python3
"""Thermal watchdog for one isolated child process group."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Iterable

DEFAULT_HWMON = Path("/sys/class/hwmon")
CSV_FIELDS = ["timestamp", "sensor", "category", "temp_c", "crit_c"]


def _read_number(path: Path) -> float | None:
    try:
        return float(path.read_text(encoding="ascii").strip()) / 1000.0
    except (OSError, ValueError):
        return None


def category_for(hwmon_name: str, label: str) -> str | None:
    name, label = hwmon_name.lower(), label.lower()
    if "k10temp" in name or "tctl" in label or "tdie" in label:
        return "cpu"
    if "amdgpu" in name and any(x in label for x in ("edge", "junction", "hotspot", "mem")):
        return "gpu"
    if "nvme" in name:
        return "nvme"
    return None


def snapshot(hwmon_root: Path = DEFAULT_HWMON) -> list[dict[str, object]]:
    readings: list[dict[str, object]] = []
    try:
        hwmons: Iterable[Path] = sorted(hwmon_root.glob("hwmon*"))
    except OSError:
        return readings
    for hwmon in hwmons:
        try:
            name = (hwmon / "name").read_text(encoding="utf-8").strip()
        except OSError:
            name = hwmon.name
        for input_path in sorted(hwmon.glob("temp*_input")):
            temp = _read_number(input_path)
            if temp is None:
                continue
            stem = input_path.name[:-6]
            try:
                label = (hwmon / f"{stem}_label").read_text(encoding="utf-8").strip()
            except OSError:
                label = stem
            category = category_for(name, label)
            if category is None:
                continue
            readings.append({
                "sensor": f"{name}:{label}",
                "category": category,
                "temp_c": temp,
                "crit_c": _read_number(hwmon / f"{stem}_crit"),
            })
    return readings


def _append(log_dir: Path, rows: list[dict[str, object]]) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / "temps.csv"
    write_header = not path.exists() or path.stat().st_size == 0
    stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({"timestamp": stamp, **row})


def _kill_group(pgid: int, grace: float = 0.4) -> None:
    """Signal only the session/process group created for the wrapped command."""
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + grace
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    try:
        os.killpg(pgid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _abort_reason(rows: list[dict[str, object]], streaks: dict[str, int]) -> dict[str, object] | None:
    for row in rows:
        temp = float(row["temp_c"])
        crit = row["crit_c"]
        why = None
        if temp >= 95.0:
            why = "temperature >= 95C"
        elif crit is not None and temp >= float(crit):
            why = "sensor crit reached"
        sensor = str(row["sensor"])
        streaks[sensor] = streaks.get(sensor, 0) + 1 if temp >= 92.0 else 0
        if streaks[sensor] >= 3:
            why = "3 consecutive readings >= 92C"
        if why:
            return {**row, "reason": why}
    return None


def run_guard(log_dir: Path, command: list[str], *, hwmon_root: Path = DEFAULT_HWMON,
              interval: float = 2.0) -> int:
    if not command:
        print("thermal_guard: missing command after --", file=sys.stderr)
        return 2
    log_dir.mkdir(parents=True, exist_ok=True)
    try:
        # `setsid` makes this command the leader of a new session and process
        # group. Thermal termination below targets only this group's pgid.
        child = subprocess.Popen(["setsid", *command])
    except OSError as exc:
        print(f"thermal_guard: cannot start command: {exc}", file=sys.stderr)
        return 127
    pgid = child.pid
    streaks: dict[str, int] = {}
    warned: set[str] = set()
    next_sample = time.monotonic()
    try:
        while True:
            rows = snapshot(hwmon_root)
            if not rows:
                _kill_group(pgid)
                child.wait()
                print("thermal_guard: no readable CPU Tctl/k10temp, amdgpu, or NVMe sensors", file=sys.stderr)
                return 125
            _append(log_dir, rows)
            for row in rows:
                sensor = str(row["sensor"])
                if row["category"] in {"cpu", "gpu"} and float(row["temp_c"]) >= 88.0 and sensor not in warned:
                    warned.add(sensor)
                    print(f"THERMAL WARNING: {sensor} {float(row['temp_c']):.1f}C >= 88C", file=sys.stderr, flush=True)
                elif float(row["temp_c"]) < 88.0:
                    warned.discard(sensor)
            abort = _abort_reason(rows, streaks)
            if abort:
                _kill_group(pgid)
                child.wait()
                stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                (log_dir / "ABORTED_THERMAL").write_text(
                    f"timestamp={stamp}\nsensor={abort['sensor']}\ncategory={abort['category']}\n"
                    f"reading_c={float(abort['temp_c']):.1f}\ncrit_c={abort['crit_c']}\nreason={abort['reason']}\n",
                    encoding="utf-8")
                print(f"THERMAL ABORT: {abort['sensor']} {float(abort['temp_c']):.1f}C ({abort['reason']})", file=sys.stderr)
                return 86
            status = child.poll()
            if status is not None:
                return status
            next_sample += interval
            time.sleep(max(0.0, next_sample - time.monotonic()))
    except KeyboardInterrupt:
        _kill_group(pgid)
        child.wait()
        return 130


def cooldown(log_dir: Path, *, hwmon_root: Path = DEFAULT_HWMON, interval: float = 2.0) -> int:
    """After an abort, wait for CPU Tctl/k10temp to fall below 70C."""
    while True:
        rows = snapshot(hwmon_root)
        if not rows:
            print("cooldown: no readable supported sensors", file=sys.stderr)
            return 125
        _append(log_dir, rows)
        cpus = [float(r["temp_c"]) for r in rows if r["category"] == "cpu"]
        if cpus and max(cpus) < 70.0:
            return 0
        time.sleep(interval)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=float(os.environ.get("THERMAL_SAMPLE_INTERVAL", "2")))
    parser.add_argument("--hwmon-root", type=Path, default=Path(os.environ.get("THERMAL_HWMON_ROOT", str(DEFAULT_HWMON))))
    parser.add_argument("--check-sensors", action="store_true")
    parser.add_argument("--cooldown", action="store_true")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.interval <= 0:
        parser.error("--interval must be positive")
    if args.check_sensors:
        rows = snapshot(args.hwmon_root)
        if not rows:
            print("no readable supported CPU/GPU/NVMe temperature sensors", file=sys.stderr)
            return 1
        for row in rows:
            print(f"{row['category']} {row['sensor']} {float(row['temp_c']):.1f}C")
        return 0
    if args.cooldown:
        return cooldown(args.logdir, hwmon_root=args.hwmon_root, interval=args.interval)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    return run_guard(args.logdir, command, hwmon_root=args.hwmon_root, interval=args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
