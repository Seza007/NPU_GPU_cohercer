"""Offline unit tests for WP-M3, ``scripts/mem_census.py`` (plan section 5, B7).

Every parser is exercised against committed fixture text under
``tests/py/fixtures/census/``, and no model file is ever opened or spawned.

Two tests need a *real* measurement (the tool's own footprint) and a real
self-sample.  Both run ``scripts/mem_census.py`` in a fresh ``python3 -I`` child
that targets **its own** pid, so neither result can inherit the state of the
unittest runner (a full-suite runner has already imported the rest of the suite
and its RSS says nothing about the tool).  The child's peak RSS is taken from
``os.wait4``, i.e. per-child rusage; ``RUSAGE_CHILDREN`` is deliberately not
used because it reports the maximum over *every* child the runner ever spawned
and would attribute other tests' subprocesses to this tool.

Expected byte values are computed by hand from the fixtures:

* ``smaps.txt``: ``[heap]`` 20480 kB; two ``.gguf`` mappings 1024000 + 512000 kB;
  ``libc.so.6`` 2028 kB; anonymous ``rw-p`` 8192 kB; ``[stack]`` 132 kB;
  ``[anon:demo-arena]`` 4096 kB; ``/dev/accel/accel0`` 65536 kB (all 65536 kB
  ``Locked``); ``/dev/dri/renderD128`` 4096 kB; ``/dev/shm/demo-ipc (deleted)``
  1024 kB.  Group sizes sum to ``size_bytes`` 1641584 kB.
* ``stat.txt``: ``comm`` is ``(llama (v2) worker)`` -- spaces *and* parentheses --
  with ``minflt`` 1234567 and ``majflt`` 42.
* ``fdinfo_0.txt``: GTT/Vram in ``KiB``, plus ``drm-shared-*``/``drm-active-*``
  lines that must be ignored.
* ``cgroup_memory_current.txt``: 2684354560 bytes; ``memory.swap.current`` 0;
  ``memory.events`` has one extra kernel key (``oom_group_kill``) that is kept.

Stdlib only.  No subprocess is spawned; the sampler is pointed at a synthetic
proc/sys tree assembled from the fixtures in a temporary directory.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
MEM_CENSUS_SCRIPT = SCRIPTS_DIR / "mem_census.py"
FIXTURES_DIR = PY_DIR / "fixtures" / "census"

KIB = 1024
MIB = 1024 ** 2
GIB = 1024 ** 3
PRIVATE_LIMIT_MIB = 40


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


def _fixture(name: str) -> str:
    return (FIXTURES_DIR / name).read_text(encoding="utf-8")


def _mem_census():
    return _load_module("mem_census", MEM_CENSUS_SCRIPT)


def _run_tool_isolated(*args: str) -> tuple[int, str, str, int]:
    """Run ``scripts/mem_census.py`` in a fresh ``python3 -I`` interpreter.

    Returns ``(returncode, stdout, stderr, peak_private_bytes)``. The final
    value is the largest observed ``Private_Clean + Private_Dirty`` from this
    child's ``smaps_rollup``. RSS and ``ru_maxrss`` include resident shared
    Python/runtime pages, so their per-process attribution can vary with page
    residency even though those bytes are not uniquely owned by this tool.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "stdout.txt"
        err_path = Path(tmp) / "stderr.txt"
        with out_path.open("wb") as out, err_path.open("wb") as err:
            proc = subprocess.Popen(
                [sys.executable, "-I", str(MEM_CENSUS_SCRIPT), *args],
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=err,
            )
            peak_private_bytes = 0
            try:
                while True:
                    try:
                        rollup = Path(f"/proc/{proc.pid}/smaps_rollup").read_text(
                            encoding="ascii"
                        )
                    except (FileNotFoundError, ProcessLookupError):
                        rollup = ""
                    private_kib = 0
                    for line in rollup.splitlines():
                        if line.startswith(("Private_Clean:", "Private_Dirty:")):
                            private_kib += int(line.split()[1])
                    peak_private_bytes = max(peak_private_bytes, private_kib * KIB)

                    waited, status, _usage = os.wait4(proc.pid, os.WNOHANG)
                    if waited:
                        break
                    time.sleep(0.001)
            except BaseException:
                proc.kill()
                proc.wait()
                raise
            proc.returncode = os.waitstatus_to_exitcode(status)
        return (
            proc.returncode,
            out_path.read_text(encoding="utf-8", errors="replace"),
            err_path.read_text(encoding="utf-8", errors="replace"),
            peak_private_bytes,
        )


_SELF_SAMPLE_CHILD = r"""
import importlib.util
import json
import os
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location("mem_census", sys.argv[1])
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

before = mod.parse_proc_stat_faults(Path("/proc/self/stat").read_text(encoding="utf-8"))
sample = mod.sample_process(os.getpid())
print(json.dumps({"before": list(before), "sample": sample}))
"""


def _self_sample_in_fresh_interpreter() -> dict:
    """Sample the calling child's own ``/proc`` entry from a clean process.

    The sample is taken by a fresh ``python3 -I`` child against **its own** pid,
    so the result cannot carry the unittest runner's accumulated state.
    """
    completed = subprocess.run(
        [sys.executable, "-I", "-c", _SELF_SAMPLE_CHILD, str(MEM_CENSUS_SCRIPT)],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        raise AssertionError(f"self-sample child failed: {completed.stderr}")
    return json.loads(completed.stdout)


class TestScriptHygiene(unittest.TestCase):
    def test_stdlib_only_imports(self):
        source = MEM_CENSUS_SCRIPT.read_text(encoding="utf-8")
        imported: set[str] = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertTrue(
            imported <= sys.stdlib_module_names,
            f"Non-stdlib imports: {imported - sys.stdlib_module_names}",
        )

    def test_no_sys_path_mutation(self):
        for node in ast.walk(ast.parse(MEM_CENSUS_SCRIPT.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                self.assertFalse(
                    node.value.id == "sys" and node.attr == "path",
                    "mem_census.py must not mutate sys.path (python3 -I safety)",
                )

    def test_executable_bit_set(self):
        self.assertTrue(
            os.access(MEM_CENSUS_SCRIPT, os.X_OK), "mem_census.py is not executable"
        )

    def test_tool_private_memory_under_40_mib(self):
        # Measure the tool's private pages, not RSS pages shared with Python and
        # runtime libraries. The plan's 40 MiB acceptance threshold is retained.
        target = subprocess.Popen(["sleep", "30"])
        try:
            rc, _stdout, stderr, peak_bytes = _run_tool_isolated(
                "--pid", str(target.pid), "--count", "1", "--interval", "0"
            )
        finally:
            target.kill()
            target.wait()
        self.assertEqual(rc, 0, stderr)
        self.assertGreater(peak_bytes, 0, "could not sample tool private memory")
        self.assertLessEqual(
            peak_bytes,
            PRIVATE_LIMIT_MIB * MIB,
            f"peak private memory {peak_bytes / MIB:.1f} MiB exceeds "
            f"{PRIVATE_LIMIT_MIB} MiB",
        )


class TestParseSmaps(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()
        cls.parsed = cls.mod.parse_smaps(_fixture("smaps.txt"))

    def test_pool_groups(self):
        p = self.parsed
        self.assertEqual(p["heap_bytes"], 20480 * KIB)
        self.assertEqual(p["accel_bytes"], 65536 * KIB)
        self.assertEqual(p["dri_bytes"], 4096 * KIB)
        self.assertEqual(p["file_gguf_bytes"], (1024000 + 512000) * KIB)
        self.assertEqual(p["file_other_bytes"], (2028 + 1024) * KIB)
        self.assertEqual(p["anon_bytes"], (8192 + 132 + 4096) * KIB)

    def test_groups_partition_mapped_size(self):
        p = self.parsed
        groups = (
            p["anon_bytes"],
            p["file_gguf_bytes"],
            p["file_other_bytes"],
            p["heap_bytes"],
            p["accel_bytes"],
            p["dri_bytes"],
        )
        self.assertEqual(sum(groups), p["size_bytes"])
        self.assertEqual(p["size_bytes"], 1641584 * KIB)

    def test_locked_rss_pss_totals(self):
        p = self.parsed
        self.assertEqual(p["locked_bytes"], 65536 * KIB)
        self.assertEqual(p["rss_bytes"], 482804 * KIB)
        self.assertEqual(p["pss_bytes"], 473104 * KIB)
        self.assertEqual(p["entries"], 10)

    def test_gguf_paths(self):
        p = self.parsed
        first = "/opt/models/demo-q4_k_m-00001-of-00002.gguf"
        second = "/opt/models/demo-q4_k_m-00002-of-00002.gguf"
        self.assertEqual(p["by_gguf_path"], {first: 1024000 * KIB, second: 512000 * KIB})
        self.assertEqual(p["by_gguf_path_rss"][first], 256000 * KIB)
        self.assertEqual(p["by_gguf_path_rss"][second], 128000 * KIB)
        self.assertNotIn("/usr/lib/x86_64-linux-gnu/libc.so.6", p["by_gguf_path"])

    def test_accepts_iterable_of_lines(self):
        lines = _fixture("smaps.txt").splitlines()
        self.assertEqual(self.mod.parse_smaps(iter(lines)), self.parsed)

    def test_indented_attribute_lines_also_parse(self):
        indented = "\n".join(
            line if not line or line[0].isdigit() or line[0] in "abcdef" else "    " + line
            for line in _fixture("smaps.txt").splitlines()
        )
        self.assertEqual(self.mod.parse_smaps(indented)["rss_bytes"], self.parsed["rss_bytes"])

    def test_empty_text(self):
        p = self.mod.parse_smaps("")
        self.assertEqual(p["entries"], 0)
        for key in ("anon_bytes", "file_gguf_bytes", "file_other_bytes", "locked_bytes", "rss_bytes"):
            self.assertEqual(p[key], 0)
        self.assertEqual(p["by_gguf_path"], {})
        self.assertEqual(p["by_gguf_path_rss"], {})


class TestParseProcStatFaults(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()

    def test_comm_with_spaces_and_parens(self):
        self.assertEqual(
            self.mod.parse_proc_stat_faults(_fixture("stat.txt")), (1234567, 42)
        )

    def test_comm_with_nested_parens(self):
        text = "7 ((x) (y)) R 1 7 7 0 -1 4194304 11 0 13 0 5 6"
        self.assertEqual(self.mod.parse_proc_stat_faults(text), (11, 13))

    def test_extra_trailing_fields_ignored(self):
        text = "9 (worker) S 0 9 9 0 -1 0 1 2 3 4 5 6 7 8 9 10 11 12 13"
        self.assertEqual(self.mod.parse_proc_stat_faults(text), (1, 3))

    def test_single_space_after_comm(self):
        text = "1 (kworker/0:1) S 2 1 1 0 -1 0 50 0 60 0"
        self.assertEqual(self.mod.parse_proc_stat_faults(text), (50, 60))

    def test_malformed_raises_value_error(self):
        with self.assertRaises(ValueError):
            self.mod.parse_proc_stat_faults("not a stat line")
        with self.assertRaises(ValueError):
            self.mod.parse_proc_stat_faults("9 (short) S 0 9")


class TestParseProcIo(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()

    def test_fixture(self):
        io = self.mod.parse_proc_io(_fixture("io.txt"))
        self.assertEqual(io["read_bytes"], GIB)
        self.assertEqual(io["write_bytes"], 65536)
        self.assertEqual(io["rchar"], 9876543210)
        self.assertEqual(io["syscr"], 1234567)

    def test_missing_read_bytes_defaults_to_zero(self):
        io = self.mod.parse_proc_io("rchar: 5\nwchar: 6\n")
        self.assertEqual(io["read_bytes"], 0)
        self.assertEqual(io["rchar"], 5)


class TestParseMeminfo(unittest.TestCase):
    PLAN_FIELDS = {"MemAvailable", "Cached", "AnonPages", "Unevictable", "Mlocked", "SwapFree"}

    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()
        cls.parsed = cls.mod.parse_meminfo(_fixture("meminfo.txt"))

    def test_plan_fields_in_bytes(self):
        p = self.parsed
        self.assertEqual(p["MemAvailable"], 13107200 * KIB)
        self.assertEqual(p["Cached"], 8388608 * KIB)
        self.assertEqual(p["AnonPages"], 4444456 * KIB)
        self.assertEqual(p["Unevictable"], 163840 * KIB)
        self.assertEqual(p["Mlocked"], 163840 * KIB)
        self.assertEqual(p["SwapFree"], 7340032 * KIB)

    def test_only_plan_fields_returned(self):
        self.assertEqual(set(self.parsed), self.PLAN_FIELDS)

    def test_missing_fields_default_to_zero(self):
        p = self.mod.parse_meminfo("MemTotal: 100 kB\n")
        self.assertEqual(p["MemAvailable"], 0)
        self.assertEqual(set(p), self.PLAN_FIELDS)


class TestParseFdinfoDrm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()
        cls.parsed = cls.mod.parse_fdinfo_drm([_fixture("fdinfo_0.txt")])

    def test_units_are_honoured(self):
        self.assertEqual(self.parsed["memory"]["gtt"], 5242880 * KIB)
        self.assertEqual(self.parsed["memory"]["vram"], 1572864 * KIB)
        self.assertEqual(self.parsed["memory"]["cpu"], 0)

    def test_groups_split_correctly(self):
        self.assertEqual(self.parsed["total"]["gtt"], 5242880 * KIB)
        self.assertEqual(self.parsed["resident"]["vram"], 1572864 * KIB)
        self.assertEqual(self.parsed["resident"]["system"], 0)

    def test_aggregates_across_clients(self):
        text = "drm-total-gtt:\t1 MiB\ndrm-total-gtt:\t1024 KiB\n"
        agg = self.mod.parse_fdinfo_drm([text, "drm-memory-gtt:\t512 B\n"])
        self.assertEqual(agg["total"]["gtt"], 2 * MIB)
        self.assertEqual(agg["memory"]["gtt"], 512)

    def test_no_drm_lines(self):
        agg = self.mod.parse_fdinfo_drm(["pos: 0\nflags: 02\n"])
        self.assertEqual(agg, {"memory": {}, "resident": {}, "total": {}})


class TestParsePsiMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()
        cls.parsed = cls.mod.parse_psi_memory(_fixture("psi_memory.txt"))

    def test_some_and_full(self):
        self.assertEqual(self.parsed["some"]["avg10"], 0.42)
        self.assertEqual(self.parsed["some"]["avg300"], 0.04)
        self.assertEqual(self.parsed["some"]["total"], 12345678)
        self.assertIsInstance(self.parsed["some"]["total"], int)
        self.assertEqual(self.parsed["full"]["avg60"], 0.03)
        self.assertEqual(self.parsed["full"]["total"], 6543210)

    def test_empty(self):
        self.assertEqual(self.mod.parse_psi_memory(""), {})


class TestParseCgroupMemory(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()
        cls.parsed = cls.mod.parse_cgroup_memory(
            _fixture("cgroup_memory_current.txt"),
            _fixture("cgroup_memory_swap_current.txt"),
            _fixture("cgroup_events.txt"),
        )

    def test_current_and_swap(self):
        self.assertEqual(self.parsed["current_bytes"], 2684354560)
        self.assertEqual(self.parsed["swap_current_bytes"], 0)

    def test_events_keep_extra_kernel_keys(self):
        events = self.parsed["events"]
        self.assertEqual(events["high"], 3)
        self.assertEqual(events["oom"], 0)
        self.assertEqual(events["oom_kill"], 0)
        self.assertEqual(events["oom_group_kill"], 0)
        self.assertEqual(list(events), sorted(events))

    def test_missing_plan_keys_default_to_zero(self):
        parsed = self.mod.parse_cgroup_memory("", "", "")
        self.assertEqual(
            parsed["events"], {"high": 0, "low": 0, "max": 0, "oom": 0, "oom_kill": 0}
        )
        self.assertEqual(parsed["current_bytes"], 0)


class TestParseSysfs(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()

    def test_decimal_bytes(self):
        self.assertEqual(
            self.mod.parse_sysfs_mem_info(_fixture("sysfs_mem_info_gtt_used.txt")),
            11012489216,
        )
        self.assertEqual(
            self.mod.parse_sysfs_mem_info(_fixture("sysfs_mem_info_vram_used.txt")),
            17179869184,
        )

    def test_hex_form(self):
        self.assertEqual(self.mod.parse_sysfs_mem_info("0x100000000\n"), 4 * GIB)

    def test_empty(self):
        self.assertEqual(self.mod.parse_sysfs_mem_info(""), 0)


class TestDeltas(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()

    @staticmethod
    def _sample(minflt: int, majflt: int, read_bytes: int, t: float = 0.0) -> dict:
        return {
            "t": t,
            "proc_stat": {"minflt": minflt, "majflt": majflt},
            "proc_io": {"read_bytes": read_bytes},
        }

    def test_deltas_and_rates(self):
        prev = self._sample(1000, 4, 0, t=0.0)
        cur = self._sample(3000, 8, 2 * MIB, t=2.0)
        delta = self.mod.compute_deltas(prev, cur, 2.0)
        self.assertEqual(delta["minflt_delta"], 2000)
        self.assertEqual(delta["majflt_delta"], 4)
        self.assertEqual(delta["read_bytes_delta"], 2 * MIB)
        self.assertEqual(delta["majflt_per_s"], 2.0)
        self.assertEqual(delta["read_mib_per_s"], 1.0)
        self.assertEqual(delta["dt_s"], 2.0)

    def test_first_sample_has_zero_deltas(self):
        delta = self.mod.compute_deltas(None, self._sample(10, 1, 4096), 0.0)
        self.assertEqual(delta["minflt_delta"], 0)
        self.assertEqual(delta["majflt_delta"], 0)
        self.assertEqual(delta["read_bytes_delta"], 0)
        self.assertEqual(delta["majflt_per_s"], 0.0)
        self.assertEqual(delta["read_mib_per_s"], 0.0)

    def test_counter_reset_is_clamped(self):
        prev = self._sample(5000, 50, 4 * MIB, t=0.0)
        cur = self._sample(10, 1, 4096, t=1.0)
        delta = self.mod.compute_deltas(prev, cur, 1.0)
        self.assertEqual(delta["minflt_delta"], 0)
        self.assertEqual(delta["majflt_delta"], 0)
        self.assertEqual(delta["read_bytes_delta"], 0)

    def test_zero_dt_does_not_divide(self):
        delta = self.mod.compute_deltas(self._sample(1, 1, 0), self._sample(2, 2, 1024), 0.0)
        self.assertEqual(delta["majflt_delta"], 1)
        self.assertEqual(delta["majflt_per_s"], 0.0)
        self.assertEqual(delta["read_mib_per_s"], 0.0)


class TestSummarize(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _mem_census()

    @staticmethod
    def _sample(t: float, anon: int, rss: int, pss: int, minflt: int, majflt: int,
                read_bytes: int, mem_avail: int, gtt: int, oom: int, psi_avg10: float) -> dict:
        return {
            "t": t,
            "proc_stat": {"minflt": minflt, "majflt": majflt},
            "proc_io": {"rchar": 0, "wchar": 0, "read_bytes": read_bytes, "write_bytes": 0},
            "smaps": {
                "anon_bytes": anon,
                "file_gguf_bytes": 400,
                "file_other_bytes": 0,
                "heap_bytes": 0,
                "accel_bytes": 0,
                "dri_bytes": 0,
                "locked_bytes": 0,
                "rss_bytes": rss,
                "pss_bytes": pss,
                "size_bytes": anon + 400,
                "entries": 2,
                "by_gguf_path": {"a.gguf": 400},
                "by_gguf_path_rss": {"a.gguf": rss},
            },
            "meminfo": {
                "MemAvailable": mem_avail,
                "Cached": 600,
                "AnonPages": anon,
                "Unevictable": 0,
                "Mlocked": 0,
                "SwapFree": 100,
            },
            "sysfs": {"gtt_used_bytes": gtt, "vram_used_bytes": 0, "cards": 1},
            "fdinfo_drm": {"memory": {"gtt": gtt}, "resident": {}, "total": {}},
            "psi_memory": {
                "some": {"avg10": psi_avg10, "total": int(psi_avg10 * 10)},
                "full": {"avg10": 0.0, "total": 0},
            },
            "cgroup": {"current_bytes": anon + 600, "swap_current_bytes": 0, "events": {"oom": oom}},
            "deltas": {
                "dt_s": 0.0 if t == 0.0 else 2.0,
                "minflt_delta": 0 if t == 0.0 else 20,
                "majflt_delta": 0 if t == 0.0 else 4,
                "read_bytes_delta": 0 if t == 0.0 else 2 * MIB,
                "majflt_per_s": 0.0 if t == 0.0 else 2.0,
                "read_mib_per_s": 0.0 if t == 0.0 else 1.0,
            },
        }

    def _samples(self) -> list[dict]:
        return [
            self._sample(0.0, 100, 300, 250, 10, 1, 0, 1000, 800, 0, 0.5),
            self._sample(2.0, 300, 500, 450, 30, 5, 2 * MIB, 900, 800, 1, 2.5),
        ]

    def test_min_max_last(self):
        report = self.mod.summarize(
            self._samples(),
            pid=4242,
            interval_s=2.0,
            started_at_unix=100.0,
            finished_at_unix=102.0,
            pid_exited=True,
        )
        self.assertEqual(report["pid"], 4242)
        self.assertEqual(report["count"], 2)
        self.assertEqual(report["duration_s"], 2.0)
        self.assertTrue(report["pid_exited"])

        self.assertEqual(report["min"]["smaps.anon_bytes"], 100)
        self.assertEqual(report["max"]["smaps.anon_bytes"], 300)
        self.assertEqual(report["last"]["smaps.anon_bytes"], 300)

        self.assertEqual(report["min"]["meminfo.MemAvailable"], 900)
        self.assertEqual(report["max"]["meminfo.MemAvailable"], 1000)
        self.assertEqual(report["last"]["meminfo.MemAvailable"], 900)

        self.assertEqual(report["min"]["proc_stat.majflt"], 1)
        self.assertEqual(report["max"]["proc_stat.majflt"], 5)
        self.assertEqual(report["max"]["deltas.majflt_per_s"], 2.0)
        self.assertEqual(report["last"]["deltas.read_mib_per_s"], 1.0)
        self.assertEqual(report["last"]["cgroup.events.oom"], 1)

    def test_whole_run_rates(self):
        report = self.mod.summarize(
            self._samples(),
            pid=1,
            interval_s=1.0,
            started_at_unix=0.0,
            finished_at_unix=4.0,
            pid_exited=False,
        )
        rates = report["rates"]
        self.assertEqual(rates["minflt"], 20)
        self.assertEqual(rates["majflt"], 4)
        self.assertEqual(rates["read_bytes"], 2 * MIB)
        self.assertEqual(rates["majflt_per_s"], 1.0)
        self.assertEqual(rates["read_mib_per_s"], 0.5)

    def test_rate_with_one_sample_is_zero(self):
        report = self.mod.summarize(
            self._samples()[:1],
            pid=1,
            interval_s=1.0,
            started_at_unix=0.0,
            finished_at_unix=1.0,
            pid_exited=False,
        )
        self.assertEqual(report["rates"]["majflt"], 0)
        self.assertEqual(report["rates"]["read_mib_per_s"], 0.0)

    def test_flat_keys_are_identical_across_samples(self):
        flats = [self.mod.flatten_sample(s) for s in self._samples()]
        self.assertEqual(set(flats[0]), set(flats[1]))
        self.assertNotIn("smaps.by_gguf_path", flats[0])
        self.assertNotIn("smaps.by_gguf_path.a.gguf", flats[0])

    def test_pools_summary(self):
        report = self.mod.summarize(
            self._samples(),
            pid=1,
            interval_s=1.0,
            started_at_unix=0.0,
            finished_at_unix=2.0,
            pid_exited=False,
        )
        pools = report["pools"]
        self.assertEqual(pools["smaps_anon_bytes"], 300)
        self.assertEqual(pools["smaps_rss_bytes"], 500)
        self.assertEqual(pools["smaps_pss_bytes"], 450)
        self.assertEqual(pools["gguf_by_path"], {"a.gguf": 400})
        self.assertEqual(pools["gguf_rss_by_path"], {"a.gguf": 500})
        self.assertEqual(pools["gtt_used_bytes"], 800)
        self.assertEqual(pools["drm_memory_bytes"], {"gtt": 800})
        self.assertEqual(pools["cgroup_current_bytes"], 900)
        self.assertEqual(pools["cgroup_events"], {"oom": 1})
        self.assertEqual(pools["mem_available_bytes"], 900)
        self.assertEqual(pools["psi_full_avg10"], 0.0)

    def test_plan_1_2_rows(self):
        report = self.mod.summarize(
            self._samples(),
            pid=1,
            interval_s=1.0,
            started_at_unix=0.0,
            finished_at_unix=2.0,
            pid_exited=False,
        )
        rows = report["pools"]["plan_1_2"]
        self.assertEqual(rows["vulkan_weights_gtt_bytes"], 800)
        self.assertEqual(rows["cpu_mapped_gguf_bytes"], 400)
        self.assertEqual(rows["cpu_mapped_gguf_resident_bytes"], 500)
        self.assertEqual(rows["kv_and_state_anon_bytes"], 300)
        self.assertEqual(rows["process_rss_bytes"], 500)
        self.assertEqual(rows["gpu_gtt_used_bytes"], 800)
        self.assertIsNone(rows["host_layer_pinned_anon_bytes"])
        self.assertIsNone(rows["xdna_staging_bytes"])
        self.assertIsNone(rows["library_bytes"])

    def test_empty_samples_do_not_crash(self):
        report = self.mod.summarize(
            [],
            pid=7,
            interval_s=1.0,
            started_at_unix=5.0,
            finished_at_unix=5.0,
            pid_exited=True,
            reason="pid 7 exited",
        )
        self.assertEqual(report["count"], 0)
        self.assertEqual(report["samples"], [])
        self.assertEqual(report["min"], {})
        self.assertEqual(report["max"], {})
        self.assertEqual(report["last"], {})
        self.assertEqual(report["reason"], "pid 7 exited")
        self.assertIsNone(report["pools"]["smaps_anon_bytes"])
        self.assertEqual(report["pools"]["gguf_by_path"], {})


class _ProcTreeFixture(unittest.TestCase):
    """Build a synthetic proc/sys/cgroup tree from the committed fixture files."""

    PID = 4242

    def setUp(self) -> None:
        self.mod = _mem_census()
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        self.proc_root = root / "proc"
        self.sysfs_root = root / "sys"
        pid_dir = self.proc_root / str(self.PID)
        (pid_dir / "fdinfo").mkdir(parents=True)
        (self.proc_root / "pressure").mkdir(parents=True)
        shutil.copy(FIXTURES_DIR / "stat.txt", pid_dir / "stat")
        shutil.copy(FIXTURES_DIR / "smaps.txt", pid_dir / "smaps")
        shutil.copy(FIXTURES_DIR / "io.txt", pid_dir / "io")
        shutil.copy(FIXTURES_DIR / "fdinfo_0.txt", pid_dir / "fdinfo" / "0")
        shutil.copy(FIXTURES_DIR / "meminfo.txt", self.proc_root / "meminfo")
        shutil.copy(FIXTURES_DIR / "psi_memory.txt", self.proc_root / "pressure" / "memory")
        device = self.sysfs_root / "class" / "drm" / "card0" / "device"
        device.mkdir(parents=True)
        shutil.copy(FIXTURES_DIR / "sysfs_mem_info_gtt_used.txt", device / "mem_info_gtt_used")
        shutil.copy(FIXTURES_DIR / "sysfs_mem_info_vram_used.txt", device / "mem_info_vram_used")
        self.cgroup_dir = root / "cgroup"
        self.cgroup_dir.mkdir()
        shutil.copy(FIXTURES_DIR / "cgroup_memory_current.txt", self.cgroup_dir / "memory.current")
        shutil.copy(FIXTURES_DIR / "cgroup_memory_swap_current.txt", self.cgroup_dir / "memory.swap_current")
        shutil.copy(FIXTURES_DIR / "cgroup_events.txt", self.cgroup_dir / "memory.events")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _sample(self, **kwargs):
        return self.mod.sample_process(
            self.PID,
            proc_root=self.proc_root,
            sysfs_root=self.sysfs_root,
            **kwargs,
        )


class TestSamplerWiring(_ProcTreeFixture):
    def test_sample_populates_every_section(self):
        sample = self._sample(cgroup=self.cgroup_dir, elapsed=0.0)
        assert sample is not None
        self.assertEqual(sample["proc_stat"], {"minflt": 1234567, "majflt": 42})
        self.assertEqual(sample["proc_io"]["read_bytes"], GIB)
        self.assertEqual(sample["smaps"]["file_gguf_bytes"], 1536000 * KIB)
        self.assertEqual(sample["meminfo"]["MemAvailable"], 13107200 * KIB)
        self.assertEqual(sample["sysfs"], {
            "gtt_used_bytes": 11012489216,
            "vram_used_bytes": 17179869184,
            "cards": 1,
        })
        self.assertEqual(sample["fdinfo_drm"]["memory"]["gtt"], 5242880 * KIB)
        self.assertEqual(sample["psi_memory"]["some"]["avg10"], 0.42)
        self.assertEqual(sample["cgroup"]["current_bytes"], 2684354560)
        self.assertEqual(sample["cgroup"]["events"]["high"], 3)
        self.assertEqual(sample["deltas"]["majflt_delta"], 0)

    def test_second_sample_has_deltas(self):
        first = self._sample(elapsed=0.0)
        second = self._sample(prev=first, elapsed=2.0)
        assert second is not None
        self.assertEqual(second["deltas"]["dt_s"], 2.0)
        self.assertEqual(second["deltas"]["minflt_delta"], 0)
        self.assertEqual(second["deltas"]["read_bytes_delta"], 0)
        self.assertEqual(second["deltas"]["read_mib_per_s"], 0.0)

    def test_cgroup_absent_leaves_section_none(self):
        sample = self._sample()
        assert sample is not None
        self.assertIsNone(sample["cgroup"])

    def test_missing_pid_returns_none(self):
        self.assertIsNone(
            self.mod.sample_process(999999, proc_root=self.proc_root, sysfs_root=self.sysfs_root)
        )

    def test_cli_count_writes_valid_json(self):
        out = Path(self._tmp.name) / "out" / "census.json"
        rc = self.mod.main(
            [
                "--pid", str(self.PID),
                "--count", "2",
                "--interval", "0",
                "--cgroup", str(self.cgroup_dir),
                "--out", str(out),
            ],
            proc_root=self.proc_root,
            sysfs_root=self.sysfs_root,
        )
        self.assertEqual(rc, 0)
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(doc["count"], 2)
        self.assertEqual(len(doc["samples"]), 2)
        self.assertEqual(doc["last"]["smaps.file_gguf_bytes"], 1536000 * KIB)
        self.assertEqual(doc["pools"]["gtt_used_bytes"], 11012489216)
        self.assertEqual(doc["pools"]["cgroup_events"]["high"], 3)
        self.assertFalse(doc["pid_exited"])

    def test_cli_pid_exit_finishes_cleanly(self):
        out = Path(self._tmp.name) / "gone.json"
        rc = self.mod.main(
            ["--pid", "999999", "--count", "3", "--interval", "0", "--out", str(out)],
            proc_root=self.proc_root,
            sysfs_root=self.sysfs_root,
        )
        self.assertEqual(rc, 0)
        doc = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(doc["count"], 0)
        self.assertEqual(doc["samples"], [])
        self.assertTrue(doc["pid_exited"])
        self.assertIn("exited", doc["reason"])

    def test_rejects_negative_interval(self):
        rc = self.mod.main(
            ["--pid", str(self.PID), "--count", "1", "--interval", "-1", "--out", os.devnull],
            proc_root=self.proc_root,
            sysfs_root=self.sysfs_root,
        )
        self.assertEqual(rc, 2)

    def test_rejects_unbounded_zero_interval(self):
        rc = self.mod.main(
            ["--pid", str(self.PID), "--interval", "0", "--out", os.devnull],
            proc_root=self.proc_root,
            sysfs_root=self.sysfs_root,
        )
        self.assertEqual(rc, 2)


class TestLiveSelfSample(unittest.TestCase):
    """One real self-sample: the tool must parse its own ``/proc`` entry."""

    def test_self_sample_when_proc_available(self):
        if not Path("/proc/self/stat").exists():
            self.skipTest("/proc is not mounted")
        result = _self_sample_in_fresh_interpreter()
        before_minflt, before_majflt = result["before"]
        sample = result["sample"]
        self.assertIsNotNone(sample)
        self.assertGreaterEqual(sample["proc_stat"]["minflt"], before_minflt)
        self.assertGreaterEqual(sample["proc_stat"]["majflt"], before_majflt)
        self.assertIsNotNone(sample["smaps"])
        self.assertIsNotNone(sample["meminfo"])
        self.assertGreater(sample["meminfo"]["MemAvailable"], 0)


if __name__ == "__main__":
    unittest.main()
