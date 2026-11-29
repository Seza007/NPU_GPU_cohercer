#!/usr/bin/env python3
"""Repeat one W0 llama-bench configuration and collect memory evidence.

For every repeat (a separate child process) the collector records:
  * an idle baseline sampled just before the run: MemAvailable, Mlocked,
    amdgpu GTT bytes and the /proc/vmstat counters;
  * peak values during the run, from a sampler thread (GTT bytes from
    mem_info_gtt_used, minimum MemAvailable, peak VmLck and VmRSS of the child);
  * the child's ru_maxrss from wait4 (kernel peak RSS, not a sample);
  * /proc/vmstat deltas for pswpin, pswpout, pgmajfault and oom_kill.
The decision value is the median over repeats of each llama-bench test (pp/tg).

Gates per repeat (plan v2 P0): exit 0; every expected test present; minimum
MemAvailable during the run >= --min-reserve-gib; peak GTT <= --max-gtt-gib;
no swap-in, swap-out or OOM kill.  pgmajfault is recorded but not gated: the
model is mmap-loaded, so major faults are expected during load.

Fail closed: a missing GTT counter, a missing vmstat oom_kill counter, fewer
than 3 repeats, or any gate failure gives "MEM COLLECTOR: FAIL" and exit 1.
Exit 2 is a usage error (including --repeats below 3).

Usage:
  mem_collect.py --label vulkan-off --out DIR/w0-vulkan-off.json --repeats 3 \
      --expect pp512,pp2048,pp8192,tg128 -- llama-bench -m MODEL ... -o json

Standard library only.  Linux only (uses wait4 and /proc, /sys).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
import threading
import time

GIB = 1024 ** 3
MIN_REPEATS = 3
DEFAULT_GTT_GLOB = "/sys/class/drm/card*/device/mem_info_gtt_used"
DEFAULT_MEMINFO = "/proc/meminfo"
DEFAULT_VMSTAT = "/proc/vmstat"
DEFAULT_MIN_RESERVE_GIB = 1.0
DEFAULT_MAX_GTT_GIB = 10.5
SAMPLE_INTERVAL_SEC = 0.05
VMSTAT_KEYS = ("pswpin", "pswpout", "pgmajfault", "oom_kill")
GATED_VMSTAT = ("pswpin", "pswpout", "oom_kill")


class CollectorError(Exception):
    """A required collector cannot measure what the gate needs."""


def find_gtt_path(pattern=DEFAULT_GTT_GLOB):
    """Return the single mem_info_gtt_used path, or raise CollectorError.

    Zero or several matches are both unavailable: guessing a card would make
    the GTT gate measure the wrong device.
    """
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise CollectorError("GTT_USED unavailable: no file matches %s" % pattern)
    if len(matches) > 1:
        raise CollectorError("GTT_USED unavailable: ambiguous, %d files match %s" % (len(matches), pattern))
    return matches[0]


def read_int_file(path):
    with open(path, "r", encoding="ascii") as handle:
        return int(handle.read().strip())


def read_meminfo(path=DEFAULT_MEMINFO):
    """Return {key: kB} for MemAvailable, Mlocked and SwapFree; raises if MemAvailable is missing."""
    wanted = {"MemAvailable", "Mlocked", "SwapFree"}
    out = {}
    with open(path, "r", encoding="ascii") as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            if key in wanted:
                out[key] = int(rest.split()[0])
    if "MemAvailable" not in out:
        raise CollectorError("MemAvailable unavailable in %s" % path)
    return out


def read_vmstat(path=DEFAULT_VMSTAT):
    """Return the named /proc/vmstat counters.  oom_kill must exist (fail closed)."""
    out = {}
    with open(path, "r", encoding="ascii") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) == 2 and parts[0] in VMSTAT_KEYS:
                out[parts[0]] = int(parts[1])
    missing = [key for key in VMSTAT_KEYS if key not in out]
    if missing:
        raise CollectorError("vmstat counters unavailable: %s" % ", ".join(missing))
    return out


def read_child_status(pid, proc_root="/proc"):
    """{VmLck, VmRSS} in kB for a live child, or None once it has exited."""
    try:
        with open(os.path.join(proc_root, str(pid), "status"), "r", encoding="ascii") as handle:
            found = {}
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("VmLck", "VmRSS"):
                    found[key] = int(rest.split()[0])
            return found if len(found) == 2 else None
    except (OSError, ValueError, IndexError):
        return None


def snapshot(gtt_path, meminfo_path, vmstat_path):
    mem = read_meminfo(meminfo_path)
    return {
        "MemAvailable_kB": mem["MemAvailable"],
        "Mlocked_kB": mem.get("Mlocked"),
        "SwapFree_kB": mem.get("SwapFree"),
        "GTT_bytes": read_int_file(gtt_path),
        "vmstat": read_vmstat(vmstat_path),
    }


def baseline_adjusted_peak(peak, baseline):
    """Return peak use above the immediately preceding idle baseline."""
    return max(0, peak - baseline)


class Sampler(threading.Thread):
    """Polls GTT, MemAvailable and the child's VmLck/VmRSS until stopped."""

    def __init__(self, pid, gtt_path, meminfo_path, interval=SAMPLE_INTERVAL_SEC):
        super().__init__(daemon=True)
        self.pid = pid
        self.gtt_path = gtt_path
        self.meminfo_path = meminfo_path
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = 0
        self.sample_errors = []
        self.peak_gtt_bytes = None
        self.min_mem_available_kB = None
        self.peak_vmlck_kB = None
        self.peak_vmrss_kB = None

    def _sample_once(self):
        self.samples += 1
        gtt = read_int_file(self.gtt_path)
        self.peak_gtt_bytes = gtt if self.peak_gtt_bytes is None else max(self.peak_gtt_bytes, gtt)
        avail = read_meminfo(self.meminfo_path)["MemAvailable"]
        self.min_mem_available_kB = avail if self.min_mem_available_kB is None else min(self.min_mem_available_kB, avail)
        status = read_child_status(self.pid)
        if status:
            self.peak_vmlck_kB = max(self.peak_vmlck_kB or 0, status["VmLck"])
            self.peak_vmrss_kB = max(self.peak_vmrss_kB or 0, status["VmRSS"])

    def run(self):
        while not self.stop_event.is_set():
            try:
                self._sample_once()
            except (OSError, ValueError, CollectorError) as exc:
                # Recorded, not ignored: any sample error fails the repeat's gate.
                self.sample_errors.append(str(exc))
            self.stop_event.wait(self.interval)

    def stop(self):
        self.stop_event.set()
        self.join()


def run_repeat(argv, gtt_path, meminfo_path, vmstat_path, timeout_sec, env=None):
    """Run argv once and return the measurement dict for this repeat."""
    before = snapshot(gtt_path, meminfo_path, vmstat_path)
    child_env = dict(os.environ)
    child_env.update(env or {})
    proc = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=child_env,
    )
    chunks = {"out": [], "err": []}

    def drain(stream, key):
        chunks[key].append(stream.read())

    readers = [
        threading.Thread(target=drain, args=(proc.stdout, "out"), daemon=True),
        threading.Thread(target=drain, args=(proc.stderr, "err"), daemon=True),
    ]
    for reader in readers:
        reader.start()
    timer = threading.Timer(timeout_sec, proc.kill)
    timer.start()
    sampler = Sampler(proc.pid, gtt_path, meminfo_path)
    started = time.time()
    sampler.start()
    try:
        _, status, rusage = os.wait4(proc.pid, 0)
    finally:
        timer.cancel()
        sampler.stop()
    for reader in readers:
        reader.join()
    proc.stdout.close()
    proc.stderr.close()
    proc.returncode = os.waitstatus_to_exitcode(status)
    elapsed = time.time() - started
    after = snapshot(gtt_path, meminfo_path, vmstat_path)

    peak_gtt = max(
        before["GTT_bytes"],
        after["GTT_bytes"],
        sampler.peak_gtt_bytes if sampler.peak_gtt_bytes is not None else 0,
    )
    min_avail = min(
        before["MemAvailable_kB"],
        after["MemAvailable_kB"],
        sampler.min_mem_available_kB if sampler.min_mem_available_kB is not None else before["MemAvailable_kB"],
    )
    delta = {key: after["vmstat"][key] - before["vmstat"][key] for key in VMSTAT_KEYS}
    return {
        "rc": proc.returncode,
        "timed_out": proc.returncode == -9 and elapsed >= timeout_sec,
        "elapsed_sec": round(elapsed, 3),
        "stdout": b"".join(chunks["out"]).decode("utf-8", "replace") if chunks["out"] else "",
        "stderr_tail": (b"".join(chunks["err"]).decode("utf-8", "replace") if chunks["err"] else "")[-2000:],
        "idle_before": before,
        "idle_after": after,
        "sampler_samples": sampler.samples,
        "sampler_errors": sampler.sample_errors[:5],
        "sampler_error_count": len(sampler.sample_errors),
        "peak_gtt_bytes": peak_gtt,
        "peak_gtt_above_idle_bytes": baseline_adjusted_peak(peak_gtt, before["GTT_bytes"]),
        "min_mem_available_kB": min_avail,
        "peak_rss_kB": int(rusage.ru_maxrss),
        "peak_vmlck_kB_sampled": sampler.peak_vmlck_kB,
        "peak_vmrss_kB_sampled": sampler.peak_vmrss_kB,
        "vmstat_delta": delta,
    }


def parse_bench_json(text):
    """llama-bench -o json -> {test_label: avg_ts}; test label is pp<N> or tg<N>."""
    rows = json.loads(text)
    if not isinstance(rows, list) or not rows:
        raise ValueError("llama-bench JSON has no rows")
    tests = {}
    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        if n_prompt > 0 and n_gen == 0:
            label = "pp%d" % n_prompt
        elif n_gen > 0 and n_prompt == 0:
            label = "tg%d" % n_gen
        else:
            continue
        tests[label] = float(row["avg_ts"])
    if not tests:
        raise ValueError("llama-bench JSON has no pp/tg rows")
    return tests


def gate_repeat(rep, expect, min_reserve_gib, max_gtt_gib):
    """Return the list of gate failures for one repeat (empty = pass)."""
    failures = []
    if rep.get("sampler_error_count"):
        failures.append("sampler failed %d time(s) (peak not measured): %s" % (
            rep["sampler_error_count"], rep["sampler_errors"][0]))
    if rep.get("peak_vmlck_kB_sampled") is None or rep.get("peak_vmrss_kB_sampled") is None:
        failures.append("VmLck/VmRSS peak unavailable")
    if rep["timed_out"]:
        failures.append("timed out")
    elif rep["rc"] != 0:
        failures.append("llama-bench rc=%d" % rep["rc"])
    tests = {}
    if rep["rc"] == 0 and not rep["timed_out"]:
        try:
            tests = parse_bench_json(rep["stdout"])
        except (ValueError, KeyError, TypeError) as exc:
            failures.append("cannot parse llama-bench JSON: %s" % exc)
    for label in expect:
        if label not in tests:
            failures.append("expected test %s missing" % label)
    reserve_gib = rep["min_mem_available_kB"] * 1024 / GIB
    if reserve_gib < min_reserve_gib:
        failures.append("RAM reserve %.2f GiB < %.2f GiB" % (reserve_gib, min_reserve_gib))
    peak_gib = rep["peak_gtt_bytes"] / GIB
    if peak_gib > max_gtt_gib:
        failures.append("peak GTT %.2f GiB > %.2f GiB" % (peak_gib, max_gtt_gib))
    for key in GATED_VMSTAT:
        if rep["vmstat_delta"][key] != 0:
            failures.append("%s delta %d (must be 0)" % (key, rep["vmstat_delta"][key]))
    return failures, tests


def collect(argv, label, repeats, expect, out_path, gtt_path, meminfo_path=DEFAULT_MEMINFO,
            vmstat_path=DEFAULT_VMSTAT, min_reserve_gib=DEFAULT_MIN_RESERVE_GIB,
            max_gtt_gib=DEFAULT_MAX_GTT_GIB, timeout_sec=3600.0, log=print):
    """Run all repeats, gate them, write JSON to out_path.  Returns (ok, failures)."""
    if repeats < MIN_REPEATS:
        raise CollectorError("repeats=%d rejected: at least %d repeats per configuration are required" % (repeats, MIN_REPEATS))
    if not gtt_path:
        raise CollectorError("GTT_USED unavailable: no GTT path given")
    rep_records = []
    failures = []
    for index in range(1, repeats + 1):
        try:
            rep = run_repeat(argv, gtt_path, meminfo_path, vmstat_path, timeout_sec)
        except (OSError, ValueError, CollectorError) as exc:
            # The counter vanished or became unreadable: this repeat cannot be gated.
            rep_failures = ["measurement failed: %s" % exc]
            tests = {}
            rep = {"index": index, "rc": None, "timed_out": False, "tests": {},
                   "failures": rep_failures, "error": str(exc)}
            rep_records.append(rep)
            log("[%s] repeat %d/%d: MEASUREMENT FAILED: %s" % (label, index, repeats, exc))
            failures.extend("repeat %d: %s" % (index, item) for item in rep_failures)
            continue
        rep_failures, tests = gate_repeat(rep, expect, min_reserve_gib, max_gtt_gib)
        rep["index"] = index
        rep["tests"] = tests
        rep["failures"] = rep_failures
        rep_records.append(rep)
        log("[%s] repeat %d/%d: rc=%d  %s  peakGTT=%.2fGiB  minMemAvail=%.2fGiB  peakRSS=%.2fGiB  VmLck(sampled)=%s kB  swap(in/out)=%d/%d  oom=%d  %s" % (
            label, index, repeats, rep["rc"],
            " ".join("%s=%.2f" % (k, v) for k, v in sorted(tests.items())),
            rep["peak_gtt_bytes"] / GIB,
            rep["min_mem_available_kB"] * 1024 / GIB,
            rep["peak_rss_kB"] / (1024 * 1024),
            rep["peak_vmlck_kB_sampled"],
            rep["vmstat_delta"]["pswpin"], rep["vmstat_delta"]["pswpout"], rep["vmstat_delta"]["oom_kill"],
            "OK" if not rep_failures else "GATE FAIL: " + "; ".join(rep_failures)))
        failures.extend("repeat %d: %s" % (index, item) for item in rep_failures)

    medians = {}
    for label_test in expect:
        values = [rep["tests"][label_test] for rep in rep_records if label_test in rep["tests"]]
        if len(values) == repeats:
            medians[label_test] = statistics.median(values)
    for label_test in expect:
        if label_test in medians:
            log("[%s] MEDIAN %s = %.2f t/s (n=%d)" % (label, label_test, medians[label_test], repeats))
        else:
            failures.append("median for %s not computed (need %d values)" % (label_test, repeats))

    peak_gtt = max([rep.get("peak_gtt_bytes", 0) for rep in rep_records] or [0])
    idle_gtt = [rep["idle_before"]["GTT_bytes"] for rep in rep_records if "idle_before" in rep]
    peak_gtt_delta = max([rep.get("peak_gtt_above_idle_bytes", 0) for rep in rep_records] or [0])
    log("[%s] PEAK GTT max over repeats = %.2f GiB (%.2f GiB above idle); idle GTT before runs (GiB) = %s" % (
        label, peak_gtt / GIB, peak_gtt_delta / GIB, ", ".join("%.2f" % (v / GIB) for v in idle_gtt)))

    ok = not failures
    payload = {
        "label": label,
        "argv": list(argv),
        "repeats": repeats,
        "expect": list(expect),
        "gates": {
            "min_reserve_gib": min_reserve_gib,
            "max_peak_gtt_gib": max_gtt_gib,
            "zero": list(GATED_VMSTAT),
        },
        "gtt_path": gtt_path,
        "medians_ts": medians,
        "peak_gtt_bytes_max": peak_gtt,
        "peak_gtt_above_idle_bytes_max": peak_gtt_delta,
        "runs": [{k: v for k, v in rep.items() if k != "stdout"} for rep in rep_records],
        "status": "PASS" if ok else "FAIL",
        "failures": failures,
    }
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    if ok:
        log("MEM COLLECTOR: PASS label=%s repeats=%d" % (label, repeats))
    else:
        log("MEM COLLECTOR: FAIL label=%s: %s" % (label, "; ".join(failures)))
    return ok, failures


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True, help="JSON result path")
    parser.add_argument("--repeats", type=int, required=True, help="separate processes; must be >= %d" % MIN_REPEATS)
    parser.add_argument("--expect", required=True, help="comma-separated llama-bench tests, e.g. pp512,tg128")
    parser.add_argument("--min-reserve-gib", type=float, default=DEFAULT_MIN_RESERVE_GIB)
    parser.add_argument("--max-gtt-gib", type=float, default=DEFAULT_MAX_GTT_GIB)
    parser.add_argument("--gtt-glob", default=DEFAULT_GTT_GLOB, help="sysfs GTT counter pattern (must match one file)")
    parser.add_argument("--timeout-sec", type=float, default=3600.0)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.repeats < MIN_REPEATS:
        parser.error("--repeats %d rejected: at least %d repeats per configuration" % (args.repeats, MIN_REPEATS))
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        parser.error("missing command after --")
    args.cmd = cmd
    args.expect = [item.strip() for item in args.expect.split(",") if item.strip()]
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        gtt_path = find_gtt_path(args.gtt_glob)
        ok, _ = collect(
            args.cmd, args.label, args.repeats, args.expect, args.out, gtt_path,
            min_reserve_gib=args.min_reserve_gib, max_gtt_gib=args.max_gtt_gib,
            timeout_sec=args.timeout_sec,
        )
    except CollectorError as exc:
        print("MEM COLLECTOR: FAIL label=%s: %s" % (args.label, exc))
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
