"""Self-tests for the memory guard script, the lock/guard wrapping and matrix.json integrity."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HARNESS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HARNESS)
import harness_common as hc  # noqa: E402
import matrix_runner as mr  # noqa: E402

GUARD = os.path.join(HARNESS, "harness_guarded_run.sh")


def meminfo_file(dirname, avail_kb):
    path = os.path.join(dirname, "meminfo")
    with open(path, "w", encoding="ascii") as handle:
        handle.write("MemTotal: 30000000 kB\nMemAvailable: %d kB\n" % avail_kb)
    return path


class GuardScriptTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="guard-test-")
        self.marker = os.path.join(self.dir, "ran")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def run_guard(self, avail_kb, min_gib, extra_env=None):
        info = meminfo_file(self.dir, avail_kb) if avail_kb is not None else os.path.join(self.dir, "missing")
        env = dict(os.environ, HARNESS_MEMINFO=info)
        env.update(extra_env or {})
        return subprocess.run(
            ["bash", GUARD, str(min_gib), "--", "touch", self.marker],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=60,
        )

    def test_enough_memory_runs_command(self):
        proc = self.run_guard(20 * 1024 * 1024, 17)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(os.path.exists(self.marker))

    def test_low_memory_skips_without_running(self):
        proc = self.run_guard(1000 * 1024, 17)
        self.assertEqual(proc.returncode, 77)
        self.assertIn("GUARD SKIP", proc.stderr)
        self.assertFalse(os.path.exists(self.marker))

    def test_unreadable_meminfo_skips(self):
        proc = self.run_guard(None, 17)
        self.assertEqual(proc.returncode, 77)
        self.assertFalse(os.path.exists(self.marker))

    def test_threshold_boundary_3_5_gib(self):
        exact = int(3.5 * 1024 * 1024)
        self.assertEqual(self.run_guard(exact, 3.5).returncode, 0)
        self.assertEqual(self.run_guard(exact - 1, 3.5).returncode, 77)

    def test_usage_error(self):
        proc = subprocess.run(["bash", GUARD, "17"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 2)


class MemoryHelperTest(unittest.TestCase):
    def test_mem_available_parsed_from_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = meminfo_file(tmp, 1024)
            self.assertEqual(hc.mem_available_bytes(path), 1024 * 1024)

    def test_memory_guard_reports_low_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = meminfo_file(tmp, 1024)
            saved = hc.MEMINFO
            hc.MEMINFO = path
            try:
                ok, reason = hc.memory_guard(17)
            finally:
                hc.MEMINFO = saved
            self.assertFalse(ok)
            self.assertIn("< 17.00 GiB", reason)


class WrapOrderTest(unittest.TestCase):
    def test_model_row_flock_outside_guard_outside_process(self):
        row = {"requires_model": True}
        wrapped = mr.wrap_command(["bin", "arg"], row)
        self.assertEqual(wrapped[:4], ["flock", "-w", "7200", hc.MODEL_LOCK])
        self.assertEqual(wrapped[4], str(hc.GUARD))
        self.assertEqual(wrapped[5], "17")
        self.assertEqual(wrapped[6:], ["--", "bin", "arg"])

    def test_npu_lock_between_model_lock_and_guard(self):
        row = {"requires_model": True, "requires_npu_lock": True}
        wrapped = mr.wrap_command(["bin"], row)
        self.assertEqual(wrapped[0], "flock")
        self.assertEqual(wrapped[3], hc.MODEL_LOCK)
        self.assertEqual(wrapped[4:7], ["flock", "-w", "7200"])
        self.assertEqual(wrapped[7], mr.NPU_LOCK)
        self.assertEqual(wrapped[8], str(hc.GUARD))

    def test_non_model_command_with_memory_floor(self):
        wrapped = mr.wrap_command(["test_hax_routing"], {"requires_model": False}, 3.5)
        self.assertEqual(wrapped[0], str(hc.GUARD))
        self.assertEqual(wrapped[1], "3.5")
        self.assertNotIn("flock", wrapped)

    def test_plain_command_unwrapped(self):
        self.assertEqual(mr.wrap_command(["x"], {}), ["x"])

    def test_accept_rc_and_evaluate(self):
        results = [{"label": "c", "rc": 2, "accept_rc": [0, 2], "allow_fail": False,
                    "timed_out": False, "stdout": "ok", "stderr": ""}]
        failures, _ = mr.evaluate_pass({"exit_zero": True}, results)
        self.assertEqual(failures, [])
        results[0]["accept_rc"] = [0]
        failures, _ = mr.evaluate_pass({"exit_zero": True}, results)
        self.assertTrue(failures)


def w0_repeat_problems(row):
    """Problems with W0 collector repeats: every mem_collect.py call needs >= 3 repeats."""
    problems = []
    collectors = [cmd for cmd in row.get("commands", []) if any(
        str(part).endswith("mem_collect.py") for part in cmd.get("argv", []))]
    if not collectors:
        problems.append("no mem_collect.py command")
    for cmd in collectors:
        argv = cmd["argv"]
        if "--repeats" not in argv:
            problems.append("%s: --repeats missing" % cmd.get("label"))
            continue
        value = int(argv[argv.index("--repeats") + 1])
        if value < 3:
            problems.append("%s: --repeats %d (need >= 3)" % (cmd.get("label"), value))
        bench = argv[argv.index("--") + 1:] if "--" in argv else []
        if "-r" in bench and int(bench[bench.index("-r") + 1]) != 1:
            problems.append("%s: internal -r must be 1; repeats are separate processes" % cmd.get("label"))
    return problems


class W0RepeatTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HARNESS, "matrix.json"), "r", encoding="utf-8") as handle:
            cls.row = {r["id"]: r for r in json.load(handle)["checks"]}["W0-baseline-mem"]

    def test_real_w0_has_three_repeats_everywhere(self):
        self.assertEqual(w0_repeat_problems(self.row), [])
        collectors = [c for c in self.row["commands"] if any(str(p).endswith("mem_collect.py") for p in c.get("argv", []))]
        self.assertEqual(len(collectors), 4)

    def test_two_repeat_w0_is_rejected(self):
        mutated = json.loads(json.dumps(self.row))
        for cmd in mutated["commands"]:
            if any(str(p).endswith("mem_collect.py") for p in cmd.get("argv", [])):
                cmd["argv"][cmd["argv"].index("--repeats") + 1] = "2"
                break
        problems = w0_repeat_problems(mutated)
        self.assertTrue(any("--repeats 2" in item for item in problems), problems)

    def test_collector_itself_refuses_two_repeats(self):
        collector = [c for c in self.row["commands"] if any(str(p).endswith("mem_collect.py") for p in c.get("argv", []))][0]
        argv = mr.resolve_argv(collector["argv"], "<work>")
        argv[argv.index("--repeats") + 1] = "2"
        with contextlib.redirect_stderr(io.StringIO()):
            proc = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.assertEqual(proc.returncode, 2)

    def test_w0_fails_on_unavailable_gtt_text(self):
        self.assertIn("GTT_USED unavailable", self.row["pass"]["none"])
        self.assertIn("MEM COLLECTOR: FAIL", self.row["pass"]["none"])

    def test_w0_requires_pass_for_every_config(self):
        labels = {c["label"] for c in self.row["commands"] if "mem_collect" in " ".join(c.get("argv", []))}
        self.assertEqual(labels, {"vulkan-off", "cpu-only", "no-xdna-library", "override-tensor-ot"})
        for label in labels:
            self.assertIn("MEM COLLECTOR: PASS label=%s" % label, self.row["pass"]["all"])


class RenameAndPlacementMatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HARNESS, "matrix.json"), "r", encoding="utf-8") as handle:
            cls.text = handle.read()
        cls.rows = {r["id"]: r for r in json.loads(cls.text)["checks"]}

    def test_old_token_name_gone_everywhere(self):
        self.assertNotIn("real-token-match", self.text)
        self.assertNotIn("V1-real-token", self.text)
        with open(os.path.join(HARNESS, "README.md"), encoding="utf-8") as handle:
            readme = handle.read()
        self.assertNotIn("V1-real-token-match", readme)
        self.assertIn("V1-transcript-match", readme)

    def test_transcript_row_is_exact_and_not_claimed_as_token_match(self):
        row = self.rows["V1-transcript-match"]
        self.assertTrue(row["compares"][0]["gate"]["require_exact"])
        self.assertIn("transcript", row["compares"][0]["title"].lower())
        self.assertNotIn("token-id equal", row["compares"][0]["title"].lower())

    def test_placement_uses_gguf_inventory_and_completion_marker(self):
        shell = self.rows["V1-placement"]["commands"][0]["shell"]
        self.assertIn("HARNESS_RUN_COMPLETE rc=$rc", shell)
        self.assertIn("exit $rc", shell)
        assertion = self.rows["V1-placement"]["commands"][1]["argv"]
        self.assertIn("--gguf", assertion)
        self.assertIn("{MODEL}", assertion)
        self.assertNotIn("--layers", assertion)

    def test_model_guard_documents_cooperative_semantics(self):
        self.assertIn("cooperative", self.text)


class MatrixIntegrityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(HARNESS, "matrix.json"), "r", encoding="utf-8") as handle:
            cls.text = handle.read()
        cls.matrix = json.loads(cls.text)
        cls.rows = {row["id"]: row for row in cls.matrix["checks"]}

    def test_no_or_true_swallowing(self):
        self.assertNotIn("|| true", self.text)

    def test_ids_unique(self):
        self.assertEqual(len(self.rows), len(self.matrix["checks"]))

    def test_deferred_rows_have_reasons(self):
        deferred = {rid for rid, row in self.rows.items() if row.get("status") == "deferred"}
        self.assertEqual(deferred, {"W1-q80-t1", "W2-nvfp4-t1", "W7-live-run", "W8-speed-gate"})
        for rid in deferred:
            self.assertTrue(self.rows[rid].get("reason"), rid)

    def test_new_rows_present_and_model_flags(self):
        for rid in ("V1-transcript-match", "V1-real-quality", "V1-placement"):
            self.assertTrue(self.rows[rid]["requires_model"], rid)
        self.assertIn("cohercer-preflight", self.rows)
        self.assertFalse(self.rows["cohercer-preflight"]["requires_model"])

    def test_every_model_row_is_marked(self):
        for rid, row in self.rows.items():
            if rid.startswith(("W0", "W7", "W8", "V1")):
                self.assertTrue(row["requires_model"], rid)

    def test_w6_asserts_exactly_five_of_five(self):
        patterns = [item["pattern"] for item in self.rows["W6-suite-coverage"]["pass"]["at_least"]]
        self.assertTrue(all("out of 5" in item for item in patterns))

    def test_every_hax_routing_invocation_has_memory_floor(self):
        # test_hax_routing reserves ~3 GiB; any command that runs it, directly or via
        # ctest/run_tests.sh, must carry the 3.5 GiB floor so low memory is a SKIP.
        invoking = []
        for rid, row in self.rows.items():
            for cmd in row.get("commands", []):
                argv = cmd.get("argv", [])
                runs_binary = any(part.endswith("/test_hax_routing") for part in argv)
                runs_ctest = bool(argv) and argv[0] == "ctest" and "test_hax_routing" in " ".join(argv)
                if runs_binary or runs_ctest or cmd.get("label") == "run-tests":
                    invoking.append((rid, cmd["label"], cmd.get("min_mem_available_gib")))
        self.assertTrue(invoking)
        for rid, label, floor in invoking:
            self.assertEqual(floor, 3.5, "%s/%s runs test_hax_routing without the 3.5 GiB floor" % (rid, label))

    def test_v1_placement_has_no_ncmoe(self):
        shell = self.rows["V1-placement"]["commands"][0]["shell"]
        self.assertNotIn("-ncmoe", shell)
        self.assertIn("2>&1", shell)

    def test_stock_baseline_row_is_active_and_not_npu(self):
        row = self.rows["W8-stock-baseline"]
        self.assertNotIn("status", row)
        self.assertTrue(row["requires_model"])
        self.assertFalse(row.get("requires_npu_lock", False))
        self.assertIn("--stock-only", row["commands"][-1]["argv"])

    def test_preflight_row_accepts_0_or_2_via_validator(self):
        shell = self.rows["cohercer-preflight"]["commands"][0]["shell"]
        self.assertIn("check_preflight.py", shell)
        self.assertIn("--rc", shell)

    def test_matrix_dry_run_succeeds(self):
        import contextlib
        import io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            rc = mr.main(["--dry-run", "--only", "W3,cohercer-preflight"])
        self.assertEqual(rc, 0)
        self.assertIn("DRY RUN", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
