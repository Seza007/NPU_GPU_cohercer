"""Contract tests for the ggml-xdna M0/M3/M5 scripts and internal resolutions.

Covers:
  * setup_ironenv.sh          - read-only preflight, consent gate (R-10 / G-ENV, review 3.3 #18)
  * run_stock_baselines.py    - stock matrix plan, parser, G-DEV / G-E2E gates,
                                GTT/meminfo accounting (R-10, review 2.B.1 + 3.4)
  * run_e2e_benchmarks.py     - Mode 2a / 1 / 3 / A1 matrix, G-E2E & G-K3 gates (R-7, M3)
  * run_soak_test.py          - G-SOAK schedule, fault injection, leak maths (R-9, M5)
  * conformance               - plan documents R-1..R-10; bash -n on every *.sh;
                                xdna_common.hpp defines the R-3/R-5/R-6 constants

All fixtures are synthetic and every subprocess is a stdlib-only Python script or
`bash -n`. Nothing here touches hardware, the NPU, the network, or the real $HOME,
which keeps each test well under the 250 MiB VmSize ceiling from R-10.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
REPO_ROOT = PY_DIR.parents[2]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
SETUP_SCRIPT = SCRIPTS_DIR / "setup_ironenv.sh"
BASELINE_SCRIPT = SCRIPTS_DIR / "run_stock_baselines.py"
E2E_SCRIPT = SCRIPTS_DIR / "run_e2e_benchmarks.py"
SOAK_SCRIPT = SCRIPTS_DIR / "run_soak_test.py"
COMMON_HPP = GGML_XDNA_ROOT / "src" / "xdna_common.hpp"
PLAN_MD = REPO_ROOT / "plan_ggml_xdna.md"


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _load_baselines_module():
    return _load_module("run_stock_baselines", BASELINE_SCRIPT)


def _load_e2e_module():
    return _load_module("run_e2e_benchmarks", E2E_SCRIPT)


def _load_soak_module():
    return _load_module("run_soak_test", SOAK_SCRIPT)


def _bench_json(rows: list[dict]) -> str:
    """Serialises rows the way `llama-bench -o json` does, with backend chatter."""
    body = ",\n".join("  " + json.dumps(row) for row in rows)
    return "ggml_vulkan: Found 1 Vulkan devices:\n[\n" + body + "\n]\n"


def _row(n_prompt: int, n_gen: int, avg_ts: float, stddev_ts: float = 1.0) -> dict:
    return {
        "n_prompt": n_prompt,
        "n_gen": n_gen,
        "avg_ts": avg_ts,
        "stddev_ts": stddev_ts,
        "backends": "Vulkan,CPU",
    }


def _mem_sample(unevictable: int, mlocked: int, gtt: int | None,
                available: int = 8 * 1024**3) -> dict:
    return {
        "timestamp": 0.0,
        "gtt_used": gtt,
        "meminfo": {
            "MemTotal": 24 * 1024**3,
            "MemAvailable": available,
            "Unevictable": unevictable,
            "Mlocked": mlocked,
        },
    }


# ---------------------------------------------------------------------------
# KLD text fixtures mirroring tools/perplexity/perplexity.cpp
# ---------------------------------------------------------------------------
def _kld_output(mean_kld: float, top1_pct: float, ppl_ratio: float | None = None) -> str:
    body = [
        "chunk             PPL               ln(PPL(Q)/PPL(base))          "
        "KL Divergence              \u0394p RMS            Same top p",
        "   1  6.1234  0.001234  0.002100  2.100000 %   99.100000 %",
        "",
        "====== KL divergence statistics ======",
        f"Mean    KLD: {mean_kld:10.6f} \u00b1 0.000100",
        "Maximum KLD: 0.010000",
        "Median  KLD: 0.002000",
        "",
        "====== Token probability statistics ======",
        "Mean    \u0394p: 2.100 % \u00b1 0.100",
        "RMS \u0394p    : 4.200 \u00b1 0.200 %",
        f"Same top p: {top1_pct:6.3f} \u00b1 0.010 %",
    ]
    if ppl_ratio is not None:
        body.insert(-1, f"Mean PPL(Q)/PPL(base)         : {ppl_ratio:10.6f} \u00b1 0.000100")
    return "\n".join(body) + "\n"


class TestScriptsExist(unittest.TestCase):
    def test_scripts_are_present_and_executable(self):
        for path in (SETUP_SCRIPT, BASELINE_SCRIPT, E2E_SCRIPT, SOAK_SCRIPT):
            with self.subTest(path=path.name):
                self.assertTrue(path.is_file(), f"{path} is missing")
                self.assertTrue(os.access(path, os.X_OK), f"{path} is not executable")

    def test_setup_script_is_syntactically_valid(self):
        completed = subprocess.run(["bash", "-n", str(SETUP_SCRIPT)],
                                   capture_output=True, text=True, check=False)
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_setup_script_uses_strict_mode(self):
        text = SETUP_SCRIPT.read_text(encoding="utf-8")
        self.assertRegex(text, r"(?m)^set -euo pipefail$")

    def test_python_scripts_are_stdlib_only(self):
        for path in (BASELINE_SCRIPT, E2E_SCRIPT, SOAK_SCRIPT):
            text = path.read_text(encoding="utf-8")
            for forbidden in ("import numpy", "import requests", "from numpy"):
                with self.subTest(path=path.name, forbidden=forbidden):
                    self.assertNotIn(forbidden, text)


class TestSetupIronenvCheck(unittest.TestCase):
    """`--check` must be a read-only preflight that exits 0 and writes nothing."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="xdna-home-")
        cls.fake_home = Path(cls._tmp.name)
        env = dict(os.environ)
        env["HOME"] = str(cls.fake_home)
        env.pop("GGML_XDNA_IRONENV", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        cls.completed = subprocess.run(
            ["bash", str(SETUP_SCRIPT), "--check"],
            capture_output=True, text=True, env=env, check=False,
        )
        cls.stdout = cls.completed.stdout
        cls.entry_before_install = sorted(p.name for p in cls.fake_home.iterdir())

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_exit_zero(self):
        self.assertEqual(self.completed.returncode, 0, self.completed.stderr)

    def test_creates_nothing_in_home(self):
        self.assertEqual(self.entry_before_install, [],
                         f"--check wrote into $HOME: {self.entry_before_install}")
        self.assertFalse((self.fake_home / ".local").exists())
        self.assertFalse((self.fake_home / ".cache").exists())

    def test_reports_disk_headroom_requirement(self):
        self.assertIn("disk headroom", self.stdout)
        self.assertRegex(self.stdout, r"(?:need >= \d+ GiB|< \d+ GiB required)")

    def test_reports_platform_prerequisites(self):
        for token in ("/dev/accel/accel0", "xrt-smi", "cmake", "g++", "python"):
            with self.subTest(token=token):
                self.assertIn(token, self.stdout)
        self.assertTrue("ninja" in self.stdout or "make" in self.stdout)

    def test_reports_ironenv_probe(self):
        self.assertIn("IRON venv", self.stdout)
        self.assertIn("aiecc.py", self.stdout)
        self.assertIn("clang++", self.stdout)

    def test_prints_wheel_index_install_commands(self):
        self.assertIn("--install --yes", self.stdout)
        self.assertIn("--no-cache-dir", self.stdout)
        self.assertIn("mlir_aie", self.stdout)
        self.assertIn("llvm-aie", self.stdout)
        self.assertIn("https://github.com/Xilinx/mlir-aie/releases/", self.stdout)
        self.assertIn("https://github.com/Xilinx/llvm-aie/releases/", self.stdout)
        self.assertIn("--find-links", self.stdout)

    def test_states_nothing_was_written(self):
        self.assertIn("nothing was written", self.stdout)


class TestSetupIronenvConsent(unittest.TestCase):
    """`--install` without `--yes` must refuse and write nothing."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="xdna-home-")
        self.fake_home = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        env = dict(os.environ)
        env["HOME"] = str(self.fake_home)
        env.pop("GGML_XDNA_IRONENV", None)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        return subprocess.run(["bash", str(SETUP_SCRIPT), *args],
                              capture_output=True, text=True, env=env, check=False)

    def test_install_without_yes_is_refused(self):
        completed = self._run("--install")
        self.assertNotEqual(completed.returncode, 0,
                            "install without --yes must exit non-zero")
        self.assertIn("--yes", completed.stderr)
        self.assertEqual(sorted(p.name for p in self.fake_home.iterdir()), [],
                         "refused install wrote into $HOME")

    def test_install_without_yes_creates_no_venv(self):
        self._run("--install")
        self.assertFalse((self.fake_home / ".local" / "share" / "ggml-xdna" / "ironenv").exists())

    def test_yes_alone_does_not_install(self):
        # --yes without --install stays in check mode: no writes.
        completed = self._run("--yes")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(sorted(p.name for p in self.fake_home.iterdir()), [])

    def test_unknown_option_is_rejected(self):
        completed = self._run("--definitely-not-a-flag")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("unknown option", completed.stderr)


class TestBaselinePlan(unittest.TestCase):
    """`--dry-run` must emit the exact command lines and env for every row."""

    def setUp(self):
        self.module = _load_baselines_module()
        self._tmp = tempfile.TemporaryDirectory(prefix="xdna-plugin-")
        self.plugin = Path(self._tmp.name) / "libggml-xdna.so"
        self.plugin.write_bytes(b"\x7fELF synthetic placeholder")

    def tearDown(self):
        self._tmp.cleanup()

    def test_three_stock_baselines_without_plugin(self):
        plan = self.module.build_plan(
            model="/models/synthetic.gguf",
            llama_bench="/bin/llama-bench",
            ngl=20,
            prompt_sizes=[512, 2048],
            gen_sizes=[128],
            plugin=None,
        )
        ids = [entry["id"] for entry in plan["plan"]]
        self.assertEqual(ids, ["i-default", "i-no-host", "i-no-host-no-repack"])
        self.assertTrue(any("--plugin not given" in w for w in plan["warnings"]))

    def test_five_rows_with_plugin(self):
        plan = self.module.build_plan(
            model="/models/synthetic.gguf",
            llama_bench="/bin/llama-bench",
            ngl=20,
            prompt_sizes=[512, 2048],
            gen_sizes=[128],
            plugin=str(self.plugin),
        )
        ids = [entry["id"] for entry in plan["plan"]]
        self.assertEqual(
            ids,
            ["i-default", "i-no-host", "i-no-host-no-repack", "iv-plugin-inert", "v-mode2a-accel"],
        )

    def test_default_row_flags(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512, 2048], [128], None)
        argv = plan["plan"][0]["argv"]
        self.assertEqual(argv, [
            "/bin/llama-bench", "-m", "/m.gguf", "-ngl", "20",
            "-p", "512,2048", "-n", "128", "-o", "json",
        ])
        self.assertEqual(plan["plan"][0]["env"], {})

    def test_no_host_row_flags(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], None)
        argv = plan["plan"][1]["argv"]
        self.assertIn("--no-host", argv)
        self.assertNotIn("--no-repack", argv)
        self.assertEqual(argv.count("--no-host"), 1)

    def test_no_host_no_repack_row_flags(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], None)
        argv = plan["plan"][2]["argv"]
        self.assertIn("--no-host", argv)
        self.assertIn("--no-repack", argv)
        self.assertLess(argv.index("--no-host"), argv.index("--no-repack"))

    def test_every_row_pins_ngl_sizes_and_json(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 24, [512, 2048], [128, 256], None)
        for entry in plan["plan"]:
            with self.subTest(row=entry["id"]):
                argv = entry["argv"]
                self.assertEqual(argv[argv.index("-ngl") + 1], "24")
                self.assertEqual(argv[argv.index("-p") + 1], "512,2048")
                self.assertEqual(argv[argv.index("-n") + 1], "128,256")
                self.assertEqual(argv[argv.index("-o") + 1], "json")

    def test_plugin_rows_env_vars(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], str(self.plugin))
        rows = {entry["id"]: entry for entry in plan["plan"]}
        plugin_abs = str(self.plugin.resolve())

        self.assertEqual(rows["iv-plugin-inert"]["env"], {"GGML_BACKEND_PATH": plugin_abs})
        self.assertEqual(
            rows["v-mode2a-accel"]["env"],
            {"GGML_BACKEND_PATH": plugin_abs, "GGML_XDNA_MODE": "accel"},
        )
        for stock_id in ("i-default", "i-no-host", "i-no-host-no-repack"):
            self.assertEqual(rows[stock_id]["env"], {}, f"{stock_id} must not carry env")

    def test_plugin_rows_reuse_stock_argv(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], str(self.plugin))
        rows = {entry["id"]: entry for entry in plan["plan"]}
        self.assertEqual(rows["iv-plugin-inert"]["argv"], rows["i-default"]["argv"])
        self.assertEqual(rows["v-mode2a-accel"]["argv"], rows["i-default"]["argv"])

    def test_pinned_dialect_keeps_bool_for_no_host(self):
        plan = self.module.build_plan(
            "/m.gguf", "/bin/llama-bench", 20, [512], [128], None,
            dialect=self.module.DIALECT_PINNED,
        )
        argv = plan["plan"][1]["argv"]
        self.assertEqual(argv[argv.index("--no-host") + 1], "1")
        self.assertTrue(plan["plan"][2]["notes"])

    def test_pinned_dialect_warns_rows_collapse(self):
        plan = self.module.build_plan(
            "/m.gguf", "/bin/llama-bench", 20, [512], [128], None,
            dialect=self.module.DIALECT_PINNED,
        )
        self.assertTrue(any("collapses onto" in w for w in plan["warnings"]), plan["warnings"])

    def test_spec_dialect_has_no_collapse_warning(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], None)
        self.assertFalse(any("collapses onto" in w for w in plan["warnings"]), plan["warnings"])
        self.assertNotEqual(plan["plan"][1]["argv"], plan["plan"][2]["argv"])

    def test_dry_run_cli_matches_plan(self):
        completed = subprocess.run(
            [sys.executable, str(BASELINE_SCRIPT), "--dry-run",
             "--model", "/m.gguf", "--plugin", str(self.plugin)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertEqual(len(payload["plan"]), 5)
        self.assertEqual(payload["schema"], "ggml-xdna/stock-baselines/v1")

    def test_dry_run_without_model_is_allowed(self):
        completed = subprocess.run(
            [sys.executable, str(BASELINE_SCRIPT), "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(len(json.loads(completed.stdout)["plan"]), 3)

    def test_dry_run_out_writes_json(self):
        with tempfile.TemporaryDirectory(prefix="xdna-out-") as out_dir:
            out_path = Path(out_dir) / "baselines.json"
            completed = subprocess.run(
                [sys.executable, str(BASELINE_SCRIPT), "--dry-run", "--out", str(out_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(completed.returncode, 0, completed.stderr)
            written = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(len(written["plan"]), 3)

    def test_real_run_requires_model(self):
        completed = subprocess.run(
            [sys.executable, str(BASELINE_SCRIPT), "--llama-bench", "/bin/false"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--model", completed.stderr)


class TestBaselineMemoryAccounting(unittest.TestCase):
    """GTT / meminfo collectors must work offline and surface in --dry-run."""

    @classmethod
    def setUpClass(cls):
        cls.module = _load_baselines_module()

    def test_read_gtt_used_parses_integer(self):
        with tempfile.NamedTemporaryFile("w", suffix=".gtt", delete=False) as handle:
            handle.write("1278607360\n")
            path = handle.name
        try:
            self.assertEqual(self.module.read_gtt_used(path), 1278607360)
        finally:
            os.unlink(path)

    def test_read_gtt_used_missing_node_returns_none(self):
        self.assertIsNone(self.module.read_gtt_used("/nonexistent/mem_info_gtt_used"))

    def test_read_gtt_used_garbage_returns_none(self):
        with tempfile.NamedTemporaryFile("w", suffix=".gtt", delete=False) as handle:
            handle.write("not-a-number\n")
            path = handle.name
        try:
            self.assertIsNone(self.module.read_gtt_used(path))
        finally:
            os.unlink(path)

    def test_read_meminfo_converts_kb_to_bytes(self):
        body = (
            "MemTotal:       23862436 kB\n"
            "MemFree:         3280800 kB\n"
            "MemAvailable:    9382020 kB\n"
            "Unevictable:       84873 kB\n"
            "Mlocked:            1114 kB\n"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".meminfo", delete=False) as handle:
            handle.write(body)
            path = handle.name
        try:
            meminfo = self.module.read_meminfo(path=path)
        finally:
            os.unlink(path)
        self.assertEqual(meminfo["MemTotal"], 23862436 * 1024)
        self.assertEqual(meminfo["MemAvailable"], 9382020 * 1024)
        self.assertEqual(meminfo["Unevictable"], 84873 * 1024)
        self.assertEqual(meminfo["Mlocked"], 1114 * 1024)
        self.assertNotIn("MemFree", meminfo, "only the requested keys are collected")

    def test_read_meminfo_missing_fields_are_none(self):
        with tempfile.NamedTemporaryFile("w", suffix=".meminfo", delete=False) as handle:
            handle.write("MemTotal: 1024 kB\n")
            path = handle.name
        try:
            meminfo = self.module.read_meminfo(path=path)
        finally:
            os.unlink(path)
        self.assertIsNone(meminfo["MemAvailable"])
        self.assertIsNone(meminfo["Unevictable"])

    def test_summarise_memory_samples_tracks_peak_and_retained(self):
        before = _mem_sample(1000, 100, 10_000)
        peak = _mem_sample(1500, 200, 40_000, available=7 * 1024**3)
        after = _mem_sample(1200, 100, 20_000)
        summary = self.module.summarise_memory_samples(before, [peak], after)

        gtt = summary["gtt_used"]
        self.assertEqual(gtt["before"], 10_000)
        self.assertEqual(gtt["peak"], 40_000)
        self.assertEqual(gtt["after"], 20_000)
        self.assertEqual(gtt["delta"], 30_000)
        self.assertEqual(gtt["retained"], 10_000)

        unevictable = summary["meminfo"]["Unevictable"]
        self.assertEqual(unevictable["before"], 1000)
        self.assertEqual(unevictable["peak"], 1500)
        self.assertEqual(unevictable["after"], 1200)
        self.assertEqual(unevictable["delta"], 500)
        self.assertEqual(unevictable["retained"], 200)

    def test_summarise_memavailable_uses_minimum_for_peak(self):
        before = _mem_sample(0, 0, None, available=9 * 1024**3)
        samples = [
            _mem_sample(0, 0, None, available=5 * 1024**3),
            _mem_sample(0, 0, None, available=6 * 1024**3),
        ]
        after = _mem_sample(0, 0, None, available=9 * 1024**3)
        summary = self.module.summarise_memory_samples(before, samples, after)
        # "Peak pressure" for MemAvailable is its *lowest* value.
        self.assertEqual(summary["meminfo"]["MemAvailable"]["peak"], 5 * 1024**3)

    def test_summarise_handles_unavailable_gtt(self):
        before = _mem_sample(100, 10, None)
        after = _mem_sample(100, 10, None)
        summary = self.module.summarise_memory_samples(before, [], after)
        self.assertIsNone(summary["gtt_used"]["before"])
        self.assertIsNone(summary["gtt_used"]["delta"])

    def test_memory_monitor_disabled_collects_nothing(self):
        monitor = self.module.MemoryMonitor(enabled=False)
        with monitor:
            monitor.poll()
        self.assertEqual(monitor.samples, [])
        self.assertFalse(monitor.summary()["samples"])

    def test_memory_monitor_records_before_and_after(self):
        monitor = self.module.MemoryMonitor(enabled=True,
                                            gtt_path="/nonexistent/gtt",
                                            meminfo_path="/nonexistent/meminfo")
        with monitor:
            monitor.poll()
        self.assertEqual(len(monitor.samples), 3, "enter + one poll + exit")

    def test_dry_run_reports_memory_probe(self):
        completed = subprocess.run(
            [sys.executable, str(BASELINE_SCRIPT), "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertIn("memory_probe", payload)
        probe = payload["memory_probe"]
        self.assertTrue(probe["enabled"])
        self.assertIn("gtt_used", probe)
        self.assertIn("MemAvailable", probe["meminfo"])
        self.assertIn("Unevictable", probe["meminfo"])

    def test_plan_records_memory_config(self):
        plan = self.module.build_plan("/m.gguf", "/bin/llama-bench", 20, [512], [128], None)
        self.assertEqual(plan["config"]["gtt_used_path"],
                         "/sys/class/drm/card1/device/mem_info_gtt_used")
        self.assertEqual(plan["config"]["meminfo_path"], "/proc/meminfo")
        self.assertTrue(plan["config"]["require_gtt_drop"])

    def test_gtt_comparison_can_be_disabled(self):
        plan = self.module.build_plan(
            "/m.gguf", "/bin/llama-bench", 20, [512], [128], None,
            require_gtt_drop=False,
        )
        self.assertFalse(plan["config"]["require_gtt_drop"])

    def test_run_baseline_parses_without_memory_probe(self):
        """A real subprocess run must still parse llama-bench JSON."""
        with tempfile.TemporaryDirectory(prefix="xdna-run-") as tmp:
            bench = Path(tmp) / "fake-bench"
            bench.write_text(
                "#!" + sys.executable + "\n"
                "import json, sys\n"
                "print('ggml_vulkan: chatter')\n"
                "print(json.dumps([{'n_prompt': 512, 'n_gen': 0, 'avg_ts': 100.0,\n"
                "                   'stddev_ts': 1.0, 'backends': 'Vulkan'}]))\n",
                encoding="utf-8",
            )
            bench.chmod(0o755)
            entry = {"id": "i-default", "argv": [str(bench)], "env": {}}
            result = self.module._run_baseline(
                entry, timeout=30, monitor_memory=False,
                probe_interval=0.01,
            )
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["rows"][0]["avg_ts"], 100.0)

    def test_run_baseline_flags_nonzero_exit(self):
        with tempfile.TemporaryDirectory(prefix="xdna-run-") as tmp:
            bench = Path(tmp) / "fake-bench"
            bench.write_text("#!" + sys.executable + "\nimport sys\nsys.exit(3)\n",
                             encoding="utf-8")
            bench.chmod(0o755)
            entry = {"id": "i-default", "argv": [str(bench)], "env": {}}
            result = self.module._run_baseline(
                entry, timeout=30, monitor_memory=False, probe_interval=0.01,
            )
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["returncode"], 3)


class TestParseLlamaBenchJson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_baselines_module()

    def test_parses_prefill_and_decode_rows(self):
        raw = _bench_json([
            _row(512, 0, 1000.0, 5.0),
            _row(2048, 0, 400.0, 2.0),
            _row(0, 128, 50.0, 0.5),
        ])
        rows = self.module.parse_llama_bench_json(raw)
        self.assertEqual(len(rows), 3)
        self.assertEqual([r["shape"] for r in rows], ["pp512", "pp2048", "tg128"])
        self.assertEqual(rows[0]["avg_ts"], 1000.0)
        self.assertEqual(rows[0]["stddev_ts"], 5.0)
        self.assertEqual(rows[0]["n_prompt"], 512)
        self.assertEqual(rows[0]["n_gen"], 0)
        self.assertEqual(rows[2]["n_gen"], 128)

    def test_extracts_backends(self):
        rows = self.module.parse_llama_bench_json(_bench_json([_row(512, 0, 10.0)]))
        self.assertEqual(rows[0]["backends"], "Vulkan,CPU")
        self.assertEqual(rows[0]["backends_list"], ["Vulkan", "CPU"])

    def test_pp_and_tg_combined_shape(self):
        rows = self.module.parse_llama_bench_json(_bench_json([_row(512, 128, 25.0)]))
        self.assertEqual(rows[0]["shape"], "pp512+tg128")

    def test_accepts_integer_like_floats(self):
        raw = '[{"n_prompt": "512", "n_gen": "0", "avg_ts": "1000", "stddev_ts": "5", "backends": "CPU"}]'
        rows = self.module.parse_llama_bench_json(raw)
        self.assertEqual(rows[0]["n_prompt"], 512)
        self.assertEqual(rows[0]["avg_ts"], 1000.0)

    def test_rejects_empty_output(self):
        with self.assertRaises(self.module.BenchParseError):
            self.module.parse_llama_bench_json("")
        with self.assertRaises(self.module.BenchParseError):
            self.module.parse_llama_bench_json("ggml_vulkan: no array here\n")

    def test_rejects_empty_array(self):
        with self.assertRaises(self.module.BenchParseError):
            self.module.parse_llama_bench_json("[\n]\n")

    def test_rejects_missing_field(self):
        with self.assertRaises(self.module.BenchParseError):
            self.module.parse_llama_bench_json('[{"avg_ts": 1.0, "stddev_ts": 0.1, "n_prompt": 512}]')

    def test_rejects_non_numeric_avg_ts(self):
        with self.assertRaises(self.module.BenchParseError):
            self.module.parse_llama_bench_json(
                '[{"n_prompt": 512, "n_gen": 0, "avg_ts": "fast", "stddev_ts": 1.0, "backends": "CPU"}]'
            )

    def test_ignores_chatter_brackets_before_array(self):
        # Backend probing lines can contain brackets; the array opener is a lone "[" line.
        raw = (
            "ggml_vulkan: device[0] = AMD Radeon 860M [RADV KRACKAN1]\n"
            "load_backend: loaded Vulkan backend from /usr/lib/libggml-vulkan.so\n"
            "[\n  "
            '{"n_prompt": 512, "n_gen": 0, "avg_ts": 42.0, "stddev_ts": 1.0, "backends": "Vulkan"}'
            "\n]\n"
        )
        rows = self.module.parse_llama_bench_json(raw)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["avg_ts"], 42.0)
        self.assertEqual(rows[0]["backends_list"], ["Vulkan"])

    def test_parses_real_llama_bench_line_format(self):
        # Mirrors json_printer: every field, plus a trailing samples array and comma.
        raw = (
            "[\n"
            "  {\n"
            '    "build_commit": "ece963f41b0b",\n'
            '    "backends": "Vulkan,CPU",\n'
            '    "n_prompt": 512,\n'
            '    "n_gen": 0,\n'
            '    "no_host": false,\n'
            '    "avg_ns": 1000000,\n'
            '    "stddev_ns": 5000,\n'
            '    "avg_ts": 1000.000000,\n'
            '    "stddev_ts": 5.000000,\n'
            '    "samples_ns": [ 1000000, 1001000 ],\n'
            '    "samples_ts": [ 1000.0, 999.0 ]\n'
            "  }\n"
            "]\n"
        )
        rows = self.module.parse_llama_bench_json(raw)
        self.assertEqual(rows[0]["n_prompt"], 512)
        self.assertEqual(rows[0]["avg_ts"], 1000.0)
        self.assertEqual(rows[0]["stddev_ts"], 5.0)
        self.assertEqual(rows[0]["avg_ns"], 1000000)


class TestGateEvaluators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = _load_baselines_module()

    def _rows(self, payload):
        return self.module.parse_llama_bench_json(_bench_json(payload))

    # --- G-DEV -----------------------------------------------------------
    def test_g_dev_passes_within_two_percent(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        plugin = self._rows([_row(512, 0, 1010.0), _row(0, 128, 49.5)])
        gate = self.module.evaluate_g_dev(baseline, plugin)
        self.assertTrue(gate["ok"], gate)
        self.assertEqual(gate["tolerance"], 0.02)
        self.assertEqual(len(gate["rows"]), 2)
        self.assertTrue(all(r["ok"] for r in gate["rows"]))

    def test_g_dev_fails_beyond_two_percent(self):
        baseline = self._rows([_row(512, 0, 1000.0)])
        plugin = self._rows([_row(512, 0, 1050.0)])
        gate = self.module.evaluate_g_dev(baseline, plugin)
        self.assertFalse(gate["ok"])
        self.assertFalse(gate["rows"][0]["ok"])
        self.assertAlmostEqual(gate["rows"][0]["rel_delta"], 0.05, places=6)

    def test_g_dev_boundary_exactly_two_percent(self):
        baseline = self._rows([_row(0, 128, 100.0)])
        plugin = self._rows([_row(0, 128, 98.0)])
        gate = self.module.evaluate_g_dev(baseline, plugin)
        self.assertTrue(gate["ok"])

    def test_g_dev_flags_missing_shapes(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        plugin = self._rows([_row(512, 0, 1000.0)])
        gate = self.module.evaluate_g_dev(baseline, plugin)
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["missing_shapes"], ["tg128"])

    # --- G-E2E -----------------------------------------------------------
    def test_g_e2e_prefill_speedup_passes(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(2048, 0, 400.0)])
        mode2a = self._rows([_row(512, 0, 1200.0), _row(2048, 0, 500.0)])
        gate = self.module.evaluate_g_e2e(baseline, mode2a)
        self.assertTrue(gate["ok"], gate)
        self.assertAlmostEqual(gate["rows"][0]["speedup"], 1.2, places=6)
        self.assertEqual(gate["rows"][0]["phase"], "prefill")

    def test_g_e2e_prefill_slower_fails(self):
        baseline = self._rows([_row(512, 0, 1000.0)])
        mode2a = self._rows([_row(512, 0, 900.0)])
        gate = self.module.evaluate_g_e2e(baseline, mode2a)
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["rows"][0]["phase"], "prefill")

    def test_g_e2e_decode_within_budget_passes(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        mode2a = self._rows([_row(512, 0, 1100.0), _row(0, 128, 49.5)])
        gate = self.module.evaluate_g_e2e(baseline, mode2a)
        self.assertTrue(gate["ok"], gate)
        decode = [r for r in gate["rows"] if r["phase"] == "decode"][0]
        self.assertTrue(decode["ok"])

    def test_g_e2e_decode_regression_fails(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 40.0)])
        gate = self.module.evaluate_g_e2e(baseline, mode2a)
        self.assertFalse(gate["ok"], "a 20% decode regression must fail G-E2E")
        decode = [r for r in gate["rows"] if r["phase"] == "decode"][0]
        self.assertFalse(decode["ok"])
        self.assertAlmostEqual(decode["speedup"], 0.8, places=6)

    def test_g_e2e_flags_missing_shapes(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        mode2a = self._rows([_row(512, 0, 1200.0)])
        gate = self.module.evaluate_g_e2e(baseline, mode2a)
        self.assertFalse(gate["ok"])
        self.assertEqual(gate["missing_shapes"], ["tg128"])

    def test_g_e2e_passes_when_mode2a_holds_gtt_flat(self):
        baseline = self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)])
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(
            baseline, mode2a,
            baseline_memory={"gtt_used": {"delta": 8 * 1024**3}},
            mode2a_memory={"gtt_used": {"delta": 1 * 1024**3}},
        )
        self.assertTrue(gate["ok"], gate)
        self.assertTrue(gate["memory"]["evaluated"])
        self.assertEqual(gate["memory"]["saved_bytes"], 7 * 1024**3)

    def test_g_e2e_fails_when_mode2a_gtt_grows_more(self):
        baseline = self._rows([_row(512, 0, 1000.0)])
        mode2a = self._rows([_row(512, 0, 1200.0)])
        gate = self.module.evaluate_g_e2e(
            baseline, mode2a,
            baseline_memory={"gtt_used": {"delta": 1 * 1024**3}},
            mode2a_memory={"gtt_used": {"delta": 4 * 1024**3}},
        )
        self.assertFalse(gate["ok"], "extra GTT growth must fail G-E2E even when faster")

    def test_g_e2e_skips_gtt_when_unavailable(self):
        baseline = self._rows([_row(512, 0, 1000.0)])
        mode2a = self._rows([_row(512, 0, 1200.0)])
        gate = self.module.evaluate_g_e2e(
            baseline, mode2a,
            baseline_memory={"gtt_used": {"delta": None}},
            mode2a_memory={"gtt_used": {"delta": None}},
        )
        self.assertTrue(gate["ok"], gate)
        self.assertFalse(gate["memory"]["evaluated"])

    # --- overall verdict -------------------------------------------------
    def test_overall_ok_requires_all_rows_and_gates(self):
        results = {
            "i-default": {"status": "ok"},
            "v-mode2a-accel": {"status": "ok"},
        }
        passing = {"G-E2E": {"ok": True}}
        failing = {"G-E2E": {"ok": False}}

        self.assertTrue(self.module.compute_overall_ok(results, passing))
        self.assertFalse(self.module.compute_overall_ok(results, failing),
                         "a failing gate must fail the run")
        self.assertFalse(self.module.compute_overall_ok({}, passing),
                         "an empty result set must not be reported as success")

        broken = dict(results)
        broken["i-no-host"] = {"status": "failed"}
        self.assertFalse(self.module.compute_overall_ok(broken, passing),
                         "a failed row must fail the run")

    def test_overall_ok_with_no_gates_only_checks_rows(self):
        results = {"i-default": {"status": "ok"}}
        self.assertTrue(self.module.compute_overall_ok(results, {}))


class TestE2EPlan(unittest.TestCase):
    """The G-E2E matrix must encode Mode 2a, 1, 3, A1 and both K3 passes."""

    def setUp(self):
        self.module = _load_e2e_module()

    def _plan(self, **kwargs):
        return self.module.build_plan(**kwargs)

    def test_plan_has_all_ten_rows(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        ids = [entry["id"] for entry in plan["plan"]]
        self.assertEqual(ids, [
            "i-default", "i-no-host", "i-no-host-no-repack", "v-mode2a-accel",
            "v-mode1-layer-split", "v-mode3-draft", "v-mode3-mtmd-vit",
            "v-exp-a1-ffn-split", "gk3-save-base-logits", "gk3-candidate-kld",
        ])
        self.assertEqual(plan["schema"], "ggml-xdna/e2e-benchmarks/v1")

    def test_plan_validates_clean(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        problems = self.module.validate_plan(plan)
        self.assertEqual(problems, [], problems)

    def test_mode2a_is_accel_and_never_lists_xdna0(self):
        plan = self._plan(model="/m.gguf", plugin=None, ngl=30, fit_ngl=27)
        row = {e["id"]: e for e in plan["plan"]}["v-mode2a-accel"]
        self.assertEqual(row["env"]["GGML_XDNA_MODE"], "accel")
        self.assertNotIn("--device", row["argv"])
        self.assertNotIn("-ts", row["argv"])
        self.assertEqual(row["argv"][row["argv"].index("-ngl") + 1], "27")

    def test_missing_accel_env_is_detected(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        for entry in plan["plan"]:
            if entry["id"] == "v-mode2a-accel":
                entry["env"].pop("GGML_XDNA_MODE")
        problems = self.module.validate_plan(plan)
        self.assertTrue(any("GGML_XDNA_MODE=accel" in p for p in problems), problems)

    def test_stock_rows_are_env_free(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        for entry in plan["plan"]:
            if entry["id"] in ("i-default", "i-no-host", "i-no-host-no-repack"):
                self.assertEqual(entry["env"], {})

    def test_pinned_dialect_flags_for_stock_rows(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        rows = {e["id"]: e for e in plan["plan"]}
        nh = rows["i-no-host"]["argv"]
        self.assertEqual(nh[nh.index("--no-host") + 1], "1")
        nhnr = rows["i-no-host-no-repack"]["argv"]
        self.assertEqual(nhnr[nhnr.index("--no-host") + 1], "1")
        self.assertIn("--no-repack", nhnr)

    def test_mode1_uses_device_list_and_tensor_split(self):
        plan = self._plan(model="/m.gguf", plugin=None, mode1_ngl=20,
                          mode1_split="75,25")
        row = {e["id"]: e for e in plan["plan"]}["v-mode1-layer-split"]
        argv = row["argv"]
        self.assertEqual(argv[argv.index("--device") + 1], "Vulkan0,XDNA0")
        self.assertEqual(argv[argv.index("-ts") + 1], "75,25")
        self.assertEqual(argv[argv.index("-ngl") + 1], "20")

    def test_mode3_draft_targets_xdna0(self):
        plan = self._plan(model="/m.gguf", plugin=None, draft_model="/draft.gguf")
        row = {e["id"]: e for e in plan["plan"]}["v-mode3-draft"]
        argv = row["argv"]
        self.assertEqual(argv[argv.index("-devd") + 1], "XDNA0")
        self.assertEqual(argv[argv.index("-md") + 1], "/draft.gguf")

    def test_mode3_mtmd_sets_backend_device_env(self):
        plan = self._plan(model="/m.gguf", plugin=None, mmproj="/mmproj.gguf",
                          image="/img.ppm")
        row = {e["id"]: e for e in plan["plan"]}["v-mode3-mtmd-vit"]
        self.assertEqual(row["env"]["MTMD_BACKEND_DEVICE"], "XDNA0")
        argv = row["argv"]
        self.assertEqual(argv[argv.index("--mmproj") + 1], "/mmproj.gguf")
        self.assertEqual(argv[argv.index("--image") + 1], "/img.ppm")

    def test_missing_mtmd_env_is_detected(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        for entry in plan["plan"]:
            if entry["id"] == "v-mode3-mtmd-vit":
                entry["env"].pop("MTMD_BACKEND_DEVICE")
        problems = self.module.validate_plan(plan)
        self.assertTrue(any("MTMD_BACKEND_DEVICE=XDNA0" in p for p in problems), problems)

    def test_a1_requires_ffn_pattern_and_zero_one_split(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        row = {e["id"]: e for e in plan["plan"]}["v-exp-a1-ffn-split"]
        argv = row["argv"]
        pattern = argv[argv.index("-ot") + 1]
        self.assertIn("ffn_(gate|up|down)", pattern)
        self.assertIn("XDNA_Host", pattern)
        self.assertEqual(argv[argv.index("-ts") + 1], "0,1")

    def test_a1_without_zero_one_split_is_detected(self):
        plan = self._plan(model="/m.gguf", plugin=None, a1_split="50,50")
        problems = self.module.validate_plan(plan)
        self.assertTrue(any("-ts 0,1" in p for p in problems), problems)

    def test_k3_candidate_uses_kl_divergence_against_base_logits(self):
        plan = self._plan(model="/m.gguf", plugin=None, chunks=40)
        rows = {e["id"]: e for e in plan["plan"]}
        cand = rows["gk3-candidate-kld"]["argv"]
        self.assertIn("--kl-divergence", cand)
        self.assertEqual(cand[cand.index("-ngl") + 1], "0")
        self.assertEqual(cand[cand.index("--chunks") + 1], "40")
        base = rows["gk3-save-base-logits"]["argv"]
        self.assertIn("--save-all-logits", base)
        self.assertEqual(cand[cand.index("--kl-divergence-base") + 1],
                         base[base.index("--save-all-logits") + 1],
                         "both passes must agree on the logits file")

    def test_k3_candidate_must_be_accel(self):
        plan = self._plan(model="/m.gguf", plugin=None)
        for entry in plan["plan"]:
            if entry["id"] == "gk3-candidate-kld":
                entry["env"].pop("GGML_XDNA_MODE")
        problems = self.module.validate_plan(plan)
        self.assertTrue(any("ACCEL" in p for p in problems), problems)

    def test_dry_run_cli_validates_and_needs_no_model(self):
        completed = subprocess.run(
            [sys.executable, str(E2E_SCRIPT), "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["validation"]["ok"], payload["validation"])
        self.assertEqual(len(payload["plan"]), 10)
        self.assertIn("memory_probe", payload)

    def test_dry_run_reports_placeholders_without_model(self):
        plan = self._plan(model=None, plugin=None)
        ids = {e["id"]: e for e in plan["plan"]}
        self.assertIn("<model.gguf>", ids["i-default"]["argv"])
        self.assertEqual(ids["v-mode2a-accel"]["env"]["GGML_BACKEND_PATH"],
                         "<libggml-xdna.so>")
        self.assertTrue(any("--plugin not given" in w for w in plan["warnings"]))

    def test_live_run_requires_model(self):
        completed = subprocess.run(
            [sys.executable, str(E2E_SCRIPT), "--skip-k3"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("--model", completed.stderr)

    def test_failing_validation_exits_nonzero(self):
        completed = subprocess.run(
            [sys.executable, str(E2E_SCRIPT), "--dry-run", "--a1-split", "9,1"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        payload = json.loads(completed.stdout)
        self.assertFalse(payload["validation"]["ok"])


class TestE2EGates(unittest.TestCase):
    """G-E2E multiplicity-aware thresholds and G-K3 quality maths."""

    @classmethod
    def setUpClass(cls):
        cls.module = _load_e2e_module()
        cls.baselines = _load_baselines_module()

    def _rows(self, payload):
        return self.baselines.parse_llama_bench_json(_bench_json(payload))

    def _stock(self, default_pp=1000.0, nh_pp=560.0, nhnr_pp=700.0,
               default_tg=50.0, nh_tg=45.0):
        return {
            "i-default": self._rows([_row(512, 0, default_pp), _row(0, 128, default_tg)]),
            "i-no-host": self._rows([_row(512, 0, nh_pp), _row(0, 128, nh_tg)]),
            "i-no-host-no-repack": self._rows([_row(512, 0, nhnr_pp)]),
        }

    def test_g_e2e_passes_at_exact_thresholds(self):
        stock = self._stock()
        # 1200 t/s is exactly 1.2x i-default and well past 1.8x i-no-host.
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        self.assertTrue(gate["ok"], gate)
        thresholds = {c["check"]: c["threshold"] for c in gate["checks"]}
        self.assertEqual(thresholds["pp512_speedup_vs_i-no-host"], 1.8)
        self.assertEqual(thresholds["pp512_speedup_vs_i-default"], 1.2)
        self.assertEqual(thresholds["tg128_ratio_vs_i-default"], 0.03)

    def test_g_e2e_fails_below_1_8x_no_host(self):
        stock = self._stock()
        # 1.5x i-no-host (560 * 1.5 = 840) but still >1.2x default.
        mode2a = self._rows([_row(512, 0, 840.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        self.assertFalse(gate["ok"])
        failing = [c for c in gate["checks"] if not c["ok"]]
        self.assertIn("pp512_speedup_vs_i-no-host", [c["check"] for c in failing])

    def test_g_e2e_fails_below_1_2x_default(self):
        stock = self._stock()
        # 1.8x no-host (1008) but only 1.008x default.
        mode2a = self._rows([_row(512, 0, 1008.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        self.assertFalse(gate["ok"])
        failing = [c["check"] for c in gate["checks"] if not c["ok"]]
        self.assertIn("pp512_speedup_vs_i-default", failing)

    def test_g_e2e_decode_tolerance_is_three_percent(self):
        stock = self._stock()
        # 2.5% slower decode: inside the +-3% band.
        mode2a = self._rows([_row(512, 0, 1100.0), _row(0, 128, 48.75)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        decode_check = [c for c in gate["checks"]
                        if c["check"] == "tg128_ratio_vs_i-default"][0]
        self.assertTrue(decode_check["ok"], decode_check)

    def test_g_e2e_decode_beyond_three_percent_fails(self):
        stock = self._stock()
        mode2a = self._rows([_row(512, 0, 1100.0), _row(0, 128, 48.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        decode_check = [c for c in gate["checks"]
                        if c["check"] == "tg128_ratio_vs_i-default"][0]
        self.assertFalse(decode_check["ok"], "4% decode regression must breach +-3%")

    def test_g_e2e_decode_must_beat_0_90x_no_host(self):
        stock = self._stock(default_tg=50.0, nh_tg=60.0)
        # 50.0/60.0 = 0.833x no-host: fails the 0.90x floor.
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        failing = [c["check"] for c in gate["checks"] if not c["ok"]]
        self.assertIn("tg128_ratio_vs_i-no-host", failing)

    def test_g_e2e_flags_missing_stock_baseline(self):
        stock = {
            "i-default": self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)]),
            "i-no-host": self._rows([_row(512, 0, 560.0), _row(0, 128, 45.0)]),
        }
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        self.assertFalse(gate["ok"])
        self.assertIn("i-no-host-no-repack:pp512", gate["missing"])

    def test_g_e2e_gtt_memory_gate(self):
        stock = self._stock()
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(
            stock, mode2a,
            stock_memory={"i-default": {"gtt_used": {"delta": 9 * 1024**3}}},
            mode2a_memory={"gtt_used": {"delta": 2 * 1024**3}},
        )
        self.assertTrue(gate["ok"], gate)
        mem_checks = [c for c in gate["checks"] if c["kind"] == "memory"]
        self.assertEqual(len(mem_checks), 1)
        self.assertTrue(mem_checks[0]["ok"])

    def test_g_e2e_fails_on_gtt_increase(self):
        stock = self._stock()
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(
            stock, mode2a,
            stock_memory={"i-default": {"gtt_used": {"delta": 1 * 1024**3}}},
            mode2a_memory={"gtt_used": {"delta": 3 * 1024**3}},
        )
        self.assertFalse(gate["ok"])

    # --- G-K3 ------------------------------------------------------------
    def test_parse_kld_report_reads_all_fields(self):
        parsed = self.module.parse_kld_report(_kld_output(0.0012, 99.2, ppl_ratio=1.001))
        self.assertAlmostEqual(parsed["mean_kld"], 0.0012, places=6)
        self.assertAlmostEqual(parsed["same_top_p_pct"], 99.2, places=3)
        self.assertAlmostEqual(parsed["top1_ratio"], 0.992, places=4)
        self.assertAlmostEqual(parsed["ppl_ratio"], 1.001, places=6)

    def test_parse_kld_report_requires_mean_kld(self):
        with self.assertRaises(self.baselines.BenchParseError):
            self.module.parse_kld_report("no statistics here\n")

    def test_parse_kld_report_reads_plain_perplexity(self):
        text = "Final estimate: PPL = 6.1234 +/- 0.0100\n"
        # A plain run has no KLD block, so it must be rejected as a KLD report.
        with self.assertRaises(self.baselines.BenchParseError):
            self.module.parse_kld_report(text)

    def test_parse_ppl_report_reads_final_estimate(self):
        parsed = self.module.parse_ppl_report("Final estimate: PPL = 6.1234 +/- 0.0100\n")
        self.assertAlmostEqual(parsed["ppl"], 6.1234, places=4)

    def test_parse_ppl_report_requires_final_estimate(self):
        with self.assertRaises(self.baselines.BenchParseError):
            self.module.parse_ppl_report("Mean    KLD: 0.001\n")

    def test_parse_kind_maps_every_role(self):
        def kind(role):
            return self.module._parse_kind({"role": role})
        self.assertEqual(kind(self.module.ROLE_K3_CANDIDATE), "kld")
        self.assertEqual(kind(self.module.ROLE_K3_BASE), "ppl")
        self.assertEqual(kind(self.module.ROLE_MODE3_DRAFT), "raw")
        self.assertEqual(kind(self.module.ROLE_MODE3_MTMD), "raw")
        self.assertEqual(kind(self.module.ROLE_STOCK), "bench")
        self.assertEqual(kind(self.module.ROLE_MODE2A), "bench")

    def test_g_k3_passes_at_thresholds(self):
        base = {"ppl": 6.0}
        cand = self.module.parse_kld_report(_kld_output(0.003, 98.5, ppl_ratio=1.003))
        gate = self.module.evaluate_g_k3(base, cand)
        self.assertTrue(gate["ok"], gate)
        thresholds = {c["check"]: c["threshold"] for c in gate["checks"]}
        self.assertEqual(thresholds["mean_kld"], 0.003)
        self.assertEqual(thresholds["dppl"], 0.003)
        self.assertEqual(thresholds["top1_agreement"], 0.985)

    def test_g_k3_fails_on_excess_kld(self):
        cand = self.module.parse_kld_report(_kld_output(0.0031, 99.0, ppl_ratio=1.0))
        gate = self.module.evaluate_g_k3({"ppl": 6.0}, cand)
        self.assertFalse(gate["ok"])
        failing = [c["check"] for c in gate["checks"] if not c["ok"]]
        self.assertIn("mean_kld", failing)

    def test_g_k3_fails_on_excess_dppl(self):
        cand = self.module.parse_kld_report(_kld_output(0.001, 99.0, ppl_ratio=1.004))
        gate = self.module.evaluate_g_k3({"ppl": 6.0}, cand)
        self.assertFalse(gate["ok"])
        failing = [c["check"] for c in gate["checks"] if not c["ok"]]
        self.assertIn("dppl", failing)

    def test_g_k3_fails_on_low_top1(self):
        cand = self.module.parse_kld_report(_kld_output(0.001, 98.0, ppl_ratio=1.0))
        gate = self.module.evaluate_g_k3({"ppl": 6.0}, cand)
        self.assertFalse(gate["ok"])
        failing = [c["check"] for c in gate["checks"] if not c["ok"]]
        self.assertIn("top1_agreement", failing)

    def test_g_k3_uses_ppl_pair_when_no_ratio(self):
        base = {"ppl": 6.0}
        cand = self.module.parse_kld_report(_kld_output(0.001, 99.5))
        cand["ppl"] = 6.0
        gate = self.module.evaluate_g_k3(base, cand)
        dppl_check = [c for c in gate["checks"] if c["check"] == "dppl"][0]
        self.assertTrue(dppl_check["ok"], dppl_check)
        self.assertAlmostEqual(dppl_check["value"], 0.0, places=6)

    def test_render_markdown_contains_gate_verdicts(self):
        stock = self._stock()
        mode2a = self._rows([_row(512, 0, 1200.0), _row(0, 128, 50.0)])
        gate = self.module.evaluate_g_e2e(stock, mode2a)
        report = {
            "results": {
                "i-default": {"status": "ok",
                              "rows": self._rows([_row(512, 0, 1000.0), _row(0, 128, 50.0)]),
                              "memory": {"gtt_used": {"delta": 1024**3}}},
            },
            "gates": {"G-E2E": gate},
            "ok": gate["ok"],
        }
        markdown = self.module.render_markdown(report)
        self.assertIn("G-E2E", markdown)
        self.assertIn("PASS", markdown)
        self.assertIn("peak GTT delta", markdown)


class TestSoakPlan(unittest.TestCase):
    """G-SOAK schedule, fault placement and plan validation."""

    @classmethod
    def setUpClass(cls):
        cls.module = _load_soak_module()

    def test_schedule_places_exactly_n_faults(self):
        for iterations, faults in ((10, 3), (100, 3), (7, 1), (3, 3), (1, 1), (50, 0)):
            with self.subTest(iterations=iterations, faults=faults):
                schedule = self.module.build_schedule(iterations, faults)
                placed = [s for s in schedule if s["expect_fault_injection"]]
                self.assertEqual(len(placed), faults)
                self.assertEqual(len(schedule), iterations)

    def test_fault_runs_set_inject_env(self):
        schedule = self.module.build_schedule(10, 3)
        for item in schedule:
            if item["expect_fault_injection"]:
                self.assertEqual(item["env"]["GGML_XDNA_INJECT_FAULT"], "1")
            else:
                self.assertNotIn("GGML_XDNA_INJECT_FAULT", item["env"])

    def test_faults_are_spread_not_clustered(self):
        schedule = self.module.build_schedule(100, 3)
        positions = [s["iteration"] for s in schedule if s["expect_fault_injection"]]
        self.assertEqual(len(positions), 3)
        self.assertGreater(positions[1] - positions[0], 10)
        self.assertGreater(positions[2] - positions[1], 10)

    def test_cases_alternate(self):
        schedule = self.module.build_schedule(6, 0)
        cases = [s["case"] for s in schedule]
        self.assertEqual(cases, ["weights", "backend-ops"] * 3)

    def test_rejects_too_many_faults(self):
        with self.assertRaises(self.module.SoakPlanError):
            self.module.build_schedule(2, 5)

    def test_rejects_non_positive_iterations(self):
        with self.assertRaises(self.module.SoakPlanError):
            self.module.build_schedule(0, 0)

    def test_plan_includes_commands_and_env(self):
        plan = self.module.build_plan(
            cases=("weights", "backend-ops"), iterations=10, duration_sec=0.0,
            inject_faults=3, plugin="/tmp/libggml-xdna.so",
        )
        self.assertEqual(plan["schema"], "ggml-xdna/soak-test/v1")
        self.assertEqual(len(plan["plan"] if "plan" in plan else plan["schedule"]), 10)
        for command in plan["commands"].values():
            self.assertEqual(command["env"]["GGML_BACKEND_PATH"], "/tmp/libggml-xdna.so")
        self.assertIn("-b", plan["commands"]["backend-ops"]["argv"])
        self.assertEqual(
            plan["commands"]["backend-ops"]["argv"][
                plan["commands"]["backend-ops"]["argv"].index("-b") + 1],
            "XDNA0",
        )

    def test_cli_case_requires_model(self):
        with self.assertRaises(self.module.SoakPlanError):
            self.module.build_plan(
                cases=("cli",), iterations=5, duration_sec=0.0, inject_faults=1,
                llama_cli="/bin/llama-cli", model=None,
            )

    def test_unknown_case_is_rejected(self):
        with self.assertRaises(self.module.SoakPlanError):
            self.module.build_plan(
                cases=("bogus",), iterations=5, duration_sec=0.0, inject_faults=1,
            )

    def test_plan_validates_clean(self):
        plan = self.module.build_plan(
            cases=("weights", "backend-ops"), iterations=20, duration_sec=0.0,
            inject_faults=3,
        )
        self.assertEqual(self.module.validate_plan(plan), [])

    def test_dry_run_cli_emits_schedule(self):
        completed = subprocess.run(
            [sys.executable, str(SOAK_SCRIPT), "--dry-run",
             "--iterations", "12", "--inject-faults", "3"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertTrue(payload["dry_run"])
        self.assertTrue(payload["validation"]["ok"], payload["validation"])
        self.assertEqual(len(payload["schedule"]), 12)
        self.assertEqual(
            sum(1 for s in payload["schedule"] if s["expect_fault_injection"]), 3
        )
        self.assertIn("memory_probe", payload)

    def test_dry_run_rejects_more_faults_than_iterations(self):
        completed = subprocess.run(
            [sys.executable, str(SOAK_SCRIPT), "--dry-run",
             "--iterations", "2", "--inject-faults", "5"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)

    def test_live_run_requires_executable_binaries(self):
        completed = subprocess.run(
            [sys.executable, str(SOAK_SCRIPT), "--iterations", "2", "--inject-faults", "0",
             "--test-weights", "/nonexistent/test_weights_usage",
             "--test-backend-ops", "/nonexistent/test-backend-ops"],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("not executable", completed.stderr)


class TestSoakLeakDetection(unittest.TestCase):
    """Leak maths must catch pinned growth and ignore normal jitter."""

    @classmethod
    def setUpClass(cls):
        cls.module = _load_soak_module()

    def test_flat_memory_passes(self):
        samples = [_mem_sample(1_000_000, 10_000, 500_000_000) for _ in range(5)]
        verdict = self.module.detect_leak(samples)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(verdict["pinned"]["peak_drift"], 0)

    def test_small_jitter_is_tolerated(self):
        samples = [
            _mem_sample(1_000_000, 0, 500_000_000),
            _mem_sample(1_000_000 + 8 * 1024 * 1024, 0, 500_000_000),
            _mem_sample(1_000_000, 0, 500_000_000),
        ]
        verdict = self.module.detect_leak(samples)
        self.assertTrue(verdict["ok"], "8 MiB jitter is below the 64 MiB floor")

    def test_steady_pinned_growth_is_a_leak(self):
        samples = [
            _mem_sample(1_000_000_000, 0, None),
            _mem_sample(1_100_000_000, 0, None),
            _mem_sample(1_300_000_000, 0, None),
        ]
        verdict = self.module.detect_leak(samples)
        self.assertFalse(verdict["ok"], "300 MiB pinned growth is a leak")
        self.assertFalse(verdict["pinned"]["ok"])
        self.assertEqual(verdict["pinned"]["peak_drift"], 300_000_000)

    def test_gtt_growth_is_a_leak(self):
        samples = [
            _mem_sample(0, 0, 1_000_000_000),
            _mem_sample(0, 0, 2_000_000_000),
        ]
        verdict = self.module.detect_leak(samples)
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["gtt"]["ok"])

    def test_mlocked_counts_toward_pinned(self):
        samples = [
            _mem_sample(1000, 1000, None),
            _mem_sample(1000, 200_000_000, None),
        ]
        verdict = self.module.detect_leak(samples)
        self.assertFalse(verdict["ok"], "Mlocked growth is pinned growth")

    def test_unavailable_counters_are_not_a_leak(self):
        samples = [
            {"meminfo": {"MemAvailable": 8 * 1024**3}, "gtt_used": None},
            {"meminfo": {"MemAvailable": 8 * 1024**3}, "gtt_used": None},
        ]
        verdict = self.module.detect_leak(samples)
        self.assertTrue(verdict["ok"])
        self.assertFalse(verdict["pinned"]["evaluated"])
        self.assertFalse(verdict["gtt"]["evaluated"])

    def test_single_sample_is_unavailable(self):
        verdict = self.module.detect_leak([_mem_sample(1, 1, 1)])
        self.assertFalse(verdict["evaluated"])
        self.assertTrue(verdict["ok"], "no evidence is not a leak")

    def test_evaluate_soak_requires_zero_crashes(self):
        results = [
            {"iteration": 0, "status": "ok", "expect_fault_injection": False},
            {"iteration": 1, "status": "crashed", "expect_fault_injection": True},
        ]
        verdict = self.module.evaluate_soak(results, [_mem_sample(1, 1, 1)] * 2)
        self.assertFalse(verdict["ok"])
        self.assertEqual(verdict["crashes"], 1)
        self.assertEqual(verdict["crash_ids"], [1])

    def test_evaluate_soak_counts_recovered_faults(self):
        results = [
            {"iteration": i, "status": "ok", "expect_fault_injection": i in (1, 3)}
            for i in range(5)
        ]
        verdict = self.module.evaluate_soak(results, [_mem_sample(1, 1, 1)] * 5)
        self.assertTrue(verdict["ok"], verdict)
        self.assertEqual(verdict["fault_runs"], 2)
        self.assertEqual(verdict["fault_runs_recovered"], 2)
        self.assertEqual(verdict["clean_runs"], 3)


class TestSoakExecution(unittest.TestCase):
    """A real (tiny) soak run with python stubs proves the loop end to end."""

    def setUp(self):
        self.module = _load_soak_module()
        self._tmp = tempfile.TemporaryDirectory(prefix="xdna-soak-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _stub(self, name: str, exit_code: int = 0) -> str:
        path = self.tmp / name
        path.write_text(
            "#!" + sys.executable + f"\nimport sys\nsys.exit({exit_code})\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return str(path)

    def test_clean_soak_passes_with_faults(self):
        plan = self.module.build_plan(
            cases=("weights", "backend-ops"), iterations=6, duration_sec=0.0,
            inject_faults=2,
            test_weights=self._stub("weights"),
            test_backend_ops=self._stub("ops"),
        )
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        self.assertTrue(executed["gates"]["G-SOAK"]["ok"], executed["gates"])
        self.assertTrue(
            self.module.compute_overall_ok(executed["results"], executed["gates"])
        )
        statuses = [r["status"] for r in executed["results"]]
        self.assertEqual(statuses.count("ok"), 6)

    def test_crashing_command_fails_soak(self):
        plan = self.module.build_plan(
            cases=("weights",), iterations=3, duration_sec=0.0, inject_faults=1,
            test_weights=self._stub("weights", exit_code=7),
        )
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        self.assertFalse(executed["gates"]["G-SOAK"]["ok"])
        self.assertFalse(
            self.module.compute_overall_ok(executed["results"], executed["gates"])
        )
        self.assertEqual(executed["results"][0]["exit_code"], 7)

    def test_fault_env_is_forwarded_to_the_child(self):
        probe = self.tmp / "probe"
        probe.write_text(
            "#!" + sys.executable + "\n"
            "import os, sys\n"
            "sys.exit(0 if os.environ.get('GGML_XDNA_INJECT_FAULT') == '1' else 9)\n",
            encoding="utf-8",
        )
        probe.chmod(0o755)
        plan = self.module.build_plan(
            cases=("weights",), iterations=1, duration_sec=0.0, inject_faults=1,
            test_weights=str(probe),
        )
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        self.assertEqual(executed["results"][0]["status"], "ok")

    def test_markdown_render_includes_verdict(self):
        plan = self.module.build_plan(
            cases=("weights",), iterations=2, duration_sec=0.0, inject_faults=1,
            test_weights=self._stub("weights"),
        )
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        report = {"config": plan["config"], **executed,
                  "ok": self.module.compute_overall_ok(executed["results"], executed["gates"])}
        markdown = self.module.render_markdown(report)
        self.assertIn("G-SOAK", markdown)
        self.assertIn("PASS", markdown)


class TestE2EExecution(unittest.TestCase):
    """A stub-driven live run proves execute_plan + gating work end to end."""

    def setUp(self):
        self.module = _load_e2e_module()
        self._tmp = tempfile.TemporaryDirectory(prefix="xdna-e2e-")
        self.tmp = Path(self._tmp.name)
        self.bench = self._write_stub("bench", self._BENCH_STUB)
        self.perplex = self._write_stub("perplex", self._PERPLEX_STUB)

    def tearDown(self):
        self._tmp.cleanup()

    def _write_stub(self, name: str, body: str) -> str:
        path = self.tmp / name
        path.write_text("#!" + sys.executable + "\n" + body, encoding="utf-8")
        path.chmod(0o755)
        return str(path)

    # The stub reproduces the stock/ACCEL numbers so the gates are exercised.
    _BENCH_STUB = (
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "kv = {}\n"
        "for i, a in enumerate(args):\n"
        "    if a in ('-p', '-n') and i + 1 < len(args):\n"
        "        kv[a] = args[i + 1]\n"
        "def num(text):\n"
        "    try:\n"
        "        return int(text.split(',')[0])\n"
        "    except (ValueError, AttributeError):\n"
        "        return 0\n"
        "pp = num(kv.get('-p'))\n"
        "tg = num(kv.get('-n'))\n"
        "accel = os.environ.get('GGML_XDNA_MODE') == 'accel'\n"
        "no_host = '--no-host' in args\n"
        "if accel:\n"
        "    pps, tgs = 1200.0, 50.0\n"
        "elif no_host and '--no-repack' in args:\n"
        "    pps, tgs = 700.0, 48.0\n"
        "elif no_host:\n"
        "    pps, tgs = 560.0, 45.0\n"
        "else:\n"
        "    pps, tgs = 1000.0, 50.0\n"
        "rows = []\n"
        "if pp:\n"
        "    rows.append({'n_prompt': pp, 'n_gen': 0, 'avg_ts': pps, 'stddev_ts': 1.0, 'backends': 'Vulkan,CPU'})\n"
        "if tg:\n"
        "    rows.append({'n_prompt': 0, 'n_gen': tg, 'avg_ts': tgs, 'stddev_ts': 1.0, 'backends': 'Vulkan,CPU'})\n"
        "print(json.dumps(rows))\n"
    )

    _PERPLEX_STUB = (
        "import sys\n"
        "args = sys.argv[1:]\n"
        "if '--kl-divergence' in args:\n"
        "    print('Mean    KLD: 0.001200 +/- 0.000100')\n"
        "    print('Mean PPL(Q)/PPL(base)         : 1.001000 +/- 0.000100')\n"
        "    print('Same top p: 99.200 +/- 0.010 %')\n"
        "else:\n"
        "    print('Final estimate: PPL = 6.1234 +/- 0.0100')\n"
    )

    def _plan(self, **kwargs):
        options = dict(
            model=str(self.tmp / "model.gguf"),
            plugin=None,
            llama_bench=self.bench,
            llama_cli=self.bench,
            llama_perplexity=self.perplex,
            llama_mtmd=self.bench,
            kld_base_logits=str(self.tmp / "base.bin"),
        )
        options.update(kwargs)
        return self.module.build_plan(**options)

    def test_execute_plan_passes_gates(self):
        plan = self._plan()
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        statuses = {k: v["status"] for k, v in executed["results"].items()}
        self.assertEqual(set(statuses.values()), {"ok"}, statuses)
        self.assertTrue(executed["gates"]["G-E2E"]["ok"], executed["gates"]["G-E2E"])
        self.assertTrue(executed["gates"]["G-K3"]["ok"], executed["gates"]["G-K3"])
        self.assertTrue(
            self.module.compute_overall_ok(executed["results"], executed["gates"])
        )

    def test_execute_plan_fails_when_accel_is_slow(self):
        slow = self._write_stub("slow", self._BENCH_STUB.replace(
            "pps, tgs = 1200.0, 50.0", "pps, tgs = 900.0, 50.0"))
        plan = self._plan(llama_bench=slow)
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        self.assertFalse(executed["gates"]["G-E2E"]["ok"])

    def test_skip_k3_omits_quality_rows(self):
        plan = self._plan()
        executed = self.module.execute_plan(
            plan, timeout=30, monitor_memory=False, skip_k3=True,
        )
        self.assertNotIn("gk3-save-base-logits", executed["results"])
        self.assertNotIn("gk3-candidate-kld", executed["results"])
        self.assertNotIn("G-K3", executed["gates"])
        self.assertIn("G-E2E", executed["gates"])

    def test_render_markdown_handles_every_row_kind(self):
        plan = self._plan()
        executed = self.module.execute_plan(plan, timeout=30, monitor_memory=False)
        report = dict(plan)
        report.update(executed)
        report["ok"] = self.module.compute_overall_ok(
            executed["results"], executed["gates"])
        markdown = self.module.render_markdown(report)
        self.assertIn("v-mode2a-accel", markdown)
        self.assertIn("PPL 6.1234", markdown)
        self.assertIn("KLD 0.001200", markdown)
        self.assertIn("text (exit 0)", markdown)


class TestPlanConformance(unittest.TestCase):
    """Resolutions R-1..R-10 must be documented and the constants must be defined."""

    @classmethod
    def setUpClass(cls):
        cls.plan_text = PLAN_MD.read_text(encoding="utf-8")
        cls.hpp_text = COMMON_HPP.read_text(encoding="utf-8")

    def test_plan_file_exists(self):
        self.assertTrue(PLAN_MD.is_file(), f"{PLAN_MD} is missing")

    def test_plan_documents_all_ten_resolutions(self):
        for n in range(1, 11):
            with self.subTest(resolution=f"R-{n}"):
                self.assertRegex(
                    self.plan_text,
                    rf"\bR-{n}\b",
                    f"plan_ggml_xdna.md does not mention R-{n}",
                )

    def test_plan_resolutions_are_the_binding_headings(self):
        # The consolidated table/list uses the "R-n — topic" form.
        for n in range(1, 11):
            with self.subTest(resolution=f"R-{n}"):
                self.assertRegex(self.plan_text, rf"R-{n}\s*[—-]\s*\S+")

    def test_plan_contains_stock_baseline_matrix(self):
        for baseline in ("i-default", "i-no-host", "i-no-host-no-repack"):
            with self.subTest(baseline=baseline):
                self.assertIn(baseline, self.plan_text)

    def test_plan_contains_g_dev_and_g_env(self):
        self.assertRegex(self.plan_text, r"\bG-DEV\b")
        self.assertRegex(self.plan_text, r"\bG-ENV\b")

    def test_plan_contains_e2e_k3_and_soak_gates(self):
        for gate in ("G-E2E", "G-K3", "G-SOAK"):
            with self.subTest(gate=gate):
                self.assertRegex(self.plan_text, rf"\b{gate}\b")

    def test_plan_e2e_thresholds_are_the_ones_we_check(self):
        # Guard against the plan drifting away from the harness constants.
        e2e = _load_e2e_module()
        self.assertIn("1.8", self.plan_text)
        self.assertIn("0.003", self.plan_text)
        self.assertIn("98.5", self.plan_text)
        self.assertEqual(e2e.GATE_E2E_PP512_VS_NO_HOST, 1.8)
        self.assertEqual(e2e.GATE_K3_MEAN_KLD, 0.003)
        self.assertEqual(e2e.GATE_K3_TOP1, 0.985)

    def test_plan_documents_gtt_tracking_and_unevictable(self):
        self.assertIn("mem_info_gtt_used", self.plan_text)
        self.assertIn("Unevictable", self.plan_text)

    def test_plan_documents_inject_fault_hook(self):
        self.assertIn("GGML_XDNA_INJECT_FAULT", COMMON_HPP.read_text(encoding="utf-8"))

    def _assert_constant(self, name: str, value: int):
        pattern = rf"{name}\s*=\s*{value}\b"
        self.assertRegex(self.hpp_text, pattern, f"{name} = {value} not found in xdna_common.hpp")

    def test_buffer_alignment_is_256(self):
        self._assert_constant("XDNA_BUF_ALIGNMENT", 256)

    def test_default_min_batch_is_32(self):
        self._assert_constant("XDNA_DEFAULT_MIN_BATCH", 32)

    def test_tile_m_is_64(self):
        self._assert_constant("XDNA_TILE_M", 64)

    def test_tile_k_is_64(self):
        self._assert_constant("XDNA_TILE_K", 64)

    def test_tile_n_is_32(self):
        self._assert_constant("XDNA_TILE_N", 32)

    def test_tile_n_never_64(self):
        # Review 1.4: n_core = 64 overflows L1 and is forbidden.
        self.assertNotRegex(self.hpp_text, r"XDNA_TILE_N\s*=\s*64\b")

    def test_min_batch_matches_vulkan_threshold(self):
        self.assertRegex(self.plan_text, r"GGML_XDNA_MIN_BATCH.{0,40}32", )

    def test_memory_reserve_default_is_3072_mib(self):
        # R-3: get_memory() reports MemAvailable - reserve.
        self.assertRegex(self.plan_text, r"GGML_XDNA_MEM_RESERVE_MB.{0,10}3072")


class TestShellScriptSyntax(unittest.TestCase):
    """R-10: every *.sh script must pass `bash -n`."""

    def test_every_shell_script_parses(self):
        scripts = sorted(GGML_XDNA_ROOT.rglob("*.sh"))
        self.assertTrue(scripts, "expected at least one .sh script in ggml-xdna/")
        for script in scripts:
            if "build" in script.parts:
                continue
            with self.subTest(script=script.name):
                completed = subprocess.run(
                    ["bash", "-n", str(script)],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(completed.returncode, 0,
                                 f"{script}: {completed.stderr}")

    def test_setup_script_and_compile_kernels_are_covered(self):
        names = {p.name for p in GGML_XDNA_ROOT.rglob("*.sh") if "build" not in p.parts}
        self.assertIn("setup_ironenv.sh", names)
        self.assertIn("compile_kernels.sh", names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
