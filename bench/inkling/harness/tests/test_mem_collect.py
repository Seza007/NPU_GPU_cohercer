"""Self-tests for mem_collect.py (W0 memory and throughput collector).

The collector is exercised against fake /proc and sysfs files and a small
Python child that mimics llama-bench, so no model or GPU is needed.
"""

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)
import mem_collect as mc  # noqa: E402

GIB = 1024 ** 3
BENCH_JSON = '[{"n_prompt": 512, "n_gen": 0, "avg_ts": 100.0}, {"n_prompt": 0, "n_gen": 128, "avg_ts": 20.0}]'

# Child that mimics llama-bench: sets the GTT counter to a peak then a lower
# current value (written atomically, as sysfs values are whole), bumps a
# counter file to alternate repeats, and prints JSON on stdout.
CHILD = r'''
import json, os, sys, time
gtt, vmstat, counter, peak_gib, final_gib, swap_bump, json_text = sys.argv[1:8]
def atomic(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as h:
        h.write(text)
    os.replace(tmp, path)
n = int(open(counter).read()) if os.path.exists(counter) else 0
atomic(counter, str(n + 1))
atomic(gtt, str(int(float(peak_gib) * 1024**3)))
time.sleep(0.4)
atomic(gtt, str(int(float(final_gib) * 1024**3)))
if int(swap_bump):
    lines = open(vmstat).read().splitlines()
    out = []
    for line in lines:
        k, v = line.split()
        out.append("%s %d" % (k, int(v) + (int(swap_bump) if k == "pswpin" else 0)))
    atomic(vmstat, "\n".join(out) + "\n")
scale = n + 1
rows = json.loads(json_text)
for row in rows:
    if row.get("avg_ts"):
        row["avg_ts"] = row["avg_ts"] * scale
print(json.dumps(rows))
'''


def write(path, text):
    with open(path, "w", encoding="ascii") as handle:
        handle.write(text)


class FakeHost:
    """Fake /proc/meminfo, /proc/vmstat and sysfs GTT under one temp directory."""

    def __init__(self, tmp, gtt_gib=1.0, mem_avail_gib=20.0, swap_in=100, oom=0):
        self.dir = tmp
        self.gtt = os.path.join(tmp, "mem_info_gtt_used")
        self.meminfo = os.path.join(tmp, "meminfo")
        self.vmstat = os.path.join(tmp, "vmstat")
        self.counter = os.path.join(tmp, "counter")
        write(self.gtt, str(int(gtt_gib * GIB)))
        write(self.meminfo, "MemTotal: 30000000 kB\nMemAvailable: %d kB\nMlocked: 100 kB\nSwapFree: 1000 kB\n"
              % int(mem_avail_gib * 1024 * 1024))
        write(self.vmstat, "pswpin %d\npswpout 5\npgmajfault 9\noom_kill %d\n" % (swap_in, oom))

    def argv(self, json_text=BENCH_JSON, peak_gib=9.0, final_gib=2.0, swap_bump=0):
        return [sys.executable, "-c", CHILD, self.gtt, self.vmstat, self.counter,
                str(peak_gib), str(final_gib), str(swap_bump), json_text]


class GttPathTest(unittest.TestCase):
    def test_no_match_is_unavailable(self):
        with self.assertRaises(mc.CollectorError) as ctx:
            mc.find_gtt_path("/nonexistent-dir-xyz/card*/mem_info_gtt_used")
        self.assertIn("GTT_USED unavailable", str(ctx.exception))

    def test_ambiguous_glob_is_unavailable(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a", "b"):
                write(os.path.join(tmp, name), "1")
            with self.assertRaises(mc.CollectorError) as ctx:
                mc.find_gtt_path(os.path.join(tmp, "*"))
            self.assertIn("ambiguous", str(ctx.exception))

    def test_single_match_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "mem_info_gtt_used")
            write(path, "1")
            self.assertEqual(mc.find_gtt_path(os.path.join(tmp, "mem_info_gtt_used")), path)


class RepeatRejectionTest(unittest.TestCase):
    def test_two_repeats_rejected_by_parser(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                mc.parse_args(["--label", "x", "--out", "o.json", "--repeats", "2",
                               "--expect", "pp512", "--", "llama-bench"])
        self.assertEqual(ctx.exception.code, 2)

    def test_three_repeats_accepted_by_parser(self):
        args = mc.parse_args(["--label", "x", "--out", "o.json", "--repeats", "3",
                              "--expect", "pp512,tg128", "--", "llama-bench", "-m", "m"])
        self.assertEqual(args.repeats, 3)
        self.assertEqual(args.expect, ["pp512", "tg128"])
        self.assertEqual(args.cmd, ["llama-bench", "-m", "m"])

    def test_collect_api_rejects_two_repeats(self):
        with self.assertRaises(mc.CollectorError):
            mc.collect(["true"], "x", 2, ["pp512"], "/tmp/unused.json", "/tmp/unused-gtt")


class UnavailableCollectorTest(unittest.TestCase):
    def test_main_fails_when_gtt_counter_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "w0.json")
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                rc = mc.main(["--label", "vulkan-off", "--out", out, "--repeats", "3",
                              "--expect", "pp512", "--gtt-glob", os.path.join(tmp, "absent*", "x"),
                              "--", sys.executable, "-c", "pass"])
            self.assertEqual(rc, 1)
            self.assertIn("GTT_USED unavailable", buffer.getvalue())
            self.assertIn("MEM COLLECTOR: FAIL", buffer.getvalue())
            self.assertFalse(os.path.exists(out))

    def test_missing_oom_counter_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "vmstat")
            write(path, "pswpin 1\npswpout 2\n")
            with self.assertRaises(mc.CollectorError) as ctx:
                mc.read_vmstat(path)
            self.assertIn("oom_kill", str(ctx.exception))

    def test_missing_mem_available_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "meminfo")
            write(path, "MemTotal: 1 kB\n")
            with self.assertRaises(mc.CollectorError):
                mc.read_meminfo(path)

    def test_unreadable_gtt_during_run_fails_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp)
            # GTT disappears after the idle snapshot; the sampler must record errors.
            child = [sys.executable, "-c",
                     "import os,time,sys; os.remove(sys.argv[1]); time.sleep(0.3); print('[]')",
                     host.gtt]
            # Post-run snapshot cannot read the counter: the repeat must fail, not crash.
            with self.assertRaises((OSError, ValueError)):
                mc.run_repeat(child, host.gtt, host.meminfo, host.vmstat, 30)
            ok, failures = mc.collect(child, "cfg", 3, ["pp512"], os.path.join(tmp, "w.json"),
                                      host.gtt, host.meminfo, host.vmstat, log=lambda _m: None)
            self.assertFalse(ok)
            self.assertTrue(any("measurement failed" in item for item in failures), failures)


class GateTest(unittest.TestCase):
    def rep(self, **over):
        base = {
            "rc": 0, "timed_out": False, "stdout": BENCH_JSON, "sampler_error_count": 0,
            "sampler_errors": [], "min_mem_available_kB": 20 * 1024 * 1024,
            "peak_vmlck_kB_sampled": 0, "peak_vmrss_kB_sampled": 1024,
            "peak_gtt_bytes": 5 * GIB, "vmstat_delta": {"pswpin": 0, "pswpout": 0, "pgmajfault": 40, "oom_kill": 0},
        }
        base.update(over)
        return base

    def test_good_repeat_passes_and_pgmajfault_not_gated(self):
        failures, tests = mc.gate_repeat(self.rep(), ["pp512", "tg128"], 1.0, 10.5)
        self.assertEqual(failures, [])
        self.assertEqual(tests, {"pp512": 100.0, "tg128": 20.0})

    def test_missing_rss_or_locked_memory_peak_fails(self):
        failures, _ = mc.gate_repeat(self.rep(peak_vmrss_kB_sampled=None), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("VmLck/VmRSS peak unavailable" in item for item in failures))


class BaselineSubtractionTest(GateTest):
    def test_peak_gtt_is_reported_above_idle_baseline(self):
        self.assertEqual(mc.baseline_adjusted_peak(9 * GIB, 2 * GIB), 7 * GIB)
        self.assertEqual(mc.baseline_adjusted_peak(1 * GIB, 2 * GIB), 0)

    def test_low_ram_reserve_fails(self):
        failures, _ = mc.gate_repeat(self.rep(min_mem_available_kB=int(0.5 * 1024 * 1024)), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("RAM reserve" in item for item in failures))

    def test_gtt_above_ceiling_fails(self):
        failures, _ = mc.gate_repeat(self.rep(peak_gtt_bytes=int(11 * GIB)), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("peak GTT" in item for item in failures))

    def test_swap_in_fails(self):
        delta = {"pswpin": 3, "pswpout": 0, "pgmajfault": 0, "oom_kill": 0}
        failures, _ = mc.gate_repeat(self.rep(vmstat_delta=delta), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("pswpin" in item for item in failures))

    def test_swap_out_and_oom_fail(self):
        delta = {"pswpin": 0, "pswpout": 1, "pgmajfault": 0, "oom_kill": 1}
        failures, _ = mc.gate_repeat(self.rep(vmstat_delta=delta), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("pswpout" in item for item in failures))
        self.assertTrue(any("oom_kill" in item for item in failures))

    def test_missing_expected_test_fails(self):
        failures, _ = mc.gate_repeat(self.rep(), ["pp8192"], 1.0, 10.5)
        self.assertTrue(any("pp8192 missing" in item for item in failures))

    def test_nonzero_rc_fails(self):
        failures, _ = mc.gate_repeat(self.rep(rc=1), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("rc=1" in item for item in failures))

    def test_sampler_error_fails(self):
        failures, _ = mc.gate_repeat(self.rep(sampler_error_count=2, sampler_errors=["gone"]), ["pp512"], 1.0, 10.5)
        self.assertTrue(any("sampler failed 2" in item for item in failures))

    def test_bench_json_labels(self):
        self.assertEqual(mc.parse_bench_json(BENCH_JSON), {"pp512": 100.0, "tg128": 20.0})
        with self.assertRaises(ValueError):
            mc.parse_bench_json("[]")
        with self.assertRaises(ValueError):
            mc.parse_bench_json("not json")


class CollectRunTest(unittest.TestCase):
    def test_three_repeats_median_peak_and_idle(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp, gtt_gib=1.0)
            out = os.path.join(tmp, "w0.json")
            lines = []
            ok, failures = mc.collect(host.argv(), "cfg", 3, ["pp512", "tg128"], out, host.gtt,
                                      host.meminfo, host.vmstat, log=lines.append)
            self.assertTrue(ok, failures)
            with open(out, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            # Child multiplies by repeat index: 1x, 2x, 3x -> median 2x base.
            self.assertAlmostEqual(payload["medians_ts"]["pp512"], 200.0)
            self.assertAlmostEqual(payload["medians_ts"]["tg128"], 40.0)
            self.assertEqual(len(payload["runs"]), 3)
            # Peak GTT is the in-run peak (9 GiB), not the final value (2 GiB).
            self.assertAlmostEqual(payload["runs"][0]["peak_gtt_bytes"] / GIB, 9.0, places=2)
            # Idle baseline is read before each run: 1 GiB initially, then the
            # previous child's final value (2 GiB) before repeat 2 and 3.
            idle = [run["idle_before"]["GTT_bytes"] / GIB for run in payload["runs"]]
            self.assertAlmostEqual(idle[0], 1.0, places=2)
            self.assertAlmostEqual(idle[1], 2.0, places=2)
            self.assertAlmostEqual(idle[2], 2.0, places=2)
            self.assertIn("MEM COLLECTOR: PASS", "\n".join(lines))

    def test_swap_in_during_run_fails_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp)
            ok, failures = mc.collect(host.argv(swap_bump=4), "cfg", 3, ["pp512"],
                                      os.path.join(tmp, "w0.json"), host.gtt, host.meminfo, host.vmstat,
                                      log=lambda _m: None)
            self.assertFalse(ok)
            self.assertTrue(any("pswpin" in item for item in failures))

    def test_peak_gtt_over_ceiling_fails_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp)
            ok, failures = mc.collect(host.argv(peak_gib=11.0), "cfg", 3, ["pp512"],
                                      os.path.join(tmp, "w0.json"), host.gtt, host.meminfo, host.vmstat,
                                      max_gtt_gib=10.5, log=lambda _m: None)
            self.assertFalse(ok)
            self.assertTrue(any("peak GTT" in item for item in failures))

    def test_low_memory_reserve_fails_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp, mem_avail_gib=0.5)
            ok, failures = mc.collect(host.argv(), "cfg", 3, ["pp512"],
                                      os.path.join(tmp, "w0.json"), host.gtt, host.meminfo, host.vmstat,
                                      log=lambda _m: None)
            self.assertFalse(ok)
            self.assertTrue(any("RAM reserve" in item for item in failures))

    def test_failed_child_fails_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            host = FakeHost(tmp)
            ok, failures = mc.collect([sys.executable, "-c", "import sys; sys.exit(3)"], "cfg", 3, ["pp512"],
                                      os.path.join(tmp, "w0.json"), host.gtt, host.meminfo, host.vmstat,
                                      log=lambda _m: None)
            self.assertFalse(ok)
            self.assertTrue(any("rc=3" in item for item in failures))


if __name__ == "__main__":
    unittest.main()
