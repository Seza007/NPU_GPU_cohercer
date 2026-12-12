"""Unit tests for WP-M4, ``scripts/launch_guard.py`` (plan section 5 and 7.1).

Numbers are derived by hand from the section 7.1 formula:

    scope_phys = min(uma_budget - gtt_need, MemAvailable - gtt_need - margin)
    floor      = anon_need + hot_cpu_file + margin
    high       = scope_phys - margin      (+ gtt_need if gtt_charged)
    max        = scope_phys               (+ gtt_need if gtt_charged)

Reference Qwen4 IQ2_M point: uma 18.25, gtt 10.3, anon 0.5, hot 3.5,
margin 1.0, swap 2.0 GiB.  The formula truncates each GiB input to bytes, so
byte assertions allow a 1 MiB tolerance rather than chasing a 1-byte rounding
difference at the int() boundary; the GiB ratios are exact to 1e-9.

Stdlib only.  No subprocess is ever spawned here: the systemd probe is either
bypassed with ``use_systemd=`` or its ``probe_fn`` is injected, and every test
that reaches the argv builder patches ``subprocess.run``/``Popen`` to fail.
Import purity is asserted with an AST declaration whitelist plus an
``open``/``subprocess``/``Path.read_*`` sandbox around ``exec``.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
LAUNCH_GUARD_SCRIPT = SCRIPTS_DIR / "launch_guard.py"

GIB = 1024 ** 3
MIB = 1024 ** 2

UMA_GIB = 18.25
GTT_GIB = 10.3
ANON_GIB = 0.5
HOT_GIB = 3.5
MARGIN_GIB = 1.0
SWAP_GIB = 2.0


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


def _guard():
    return _load_module("launch_guard", LAUNCH_GUARD_SCRIPT)


class _NoSubprocessMixin:
    """Fail loudly if any test path spawns a process."""

    def setUp(self):
        super().setUp()
        for name in ("run", "Popen", "call", "check_call", "check_output"):
            patcher = mock.patch.object(
                subprocess,
                name,
                side_effect=AssertionError(f"test spawned subprocess.{name}"),
            )
            patcher.start()
            self.addCleanup(patcher.stop)


class _GiBAssertions:
    def assertGiB(self, actual_bytes: int, expected_gib: float, delta: float = 1e-6):
        self.assertAlmostEqual(actual_bytes / GIB, expected_gib, delta=delta)

    def assertBytes(self, actual_bytes: int, expected_gib: float):
        self.assertAlmostEqual(actual_bytes, expected_gib * GIB, delta=2 * MIB)


class TestScopeLimits(_NoSubprocessMixin, _GiBAssertions, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.guard = _guard()

    def _limits(self, mem_available_gib, **kwargs):
        return self.guard.scope_limits(
            int(UMA_GIB * GIB),
            int(GTT_GIB * GIB),
            int(mem_available_gib * GIB),
            int(ANON_GIB * GIB),
            int(HOT_GIB * GIB),
            **kwargs,
        )

    def test_uma_cap_binds(self):
        # scope_phys = min(18.25-10.3, 20.0-10.3-1.0) = min(7.95, 8.7) = 7.95
        limits = self._limits(20.0)
        self.assertIsInstance(limits, self.guard.ScopeLimits)
        self.assertTrue(limits.ok)
        self.assertGiB(limits.scope_phys_bytes, 7.95)
        self.assertGiB(limits.memory_max_bytes, 7.95)
        self.assertGiB(limits.memory_high_bytes, 6.95)
        self.assertEqual(limits.memory_swap_max_bytes, 2 * GIB)
        self.assertFalse(limits.gtt_charged)
        self.assertEqual(limits.oom_policy, "kill")

    def test_live_cap_binds(self):
        # scope_phys = min(7.95, 17.0-10.3-1.0) = 5.7 => High 4.7 / Max 5.7
        limits = self._limits(17.0)
        self.assertIsInstance(limits, self.guard.ScopeLimits)
        self.assertGiB(limits.scope_phys_bytes, 5.7)
        self.assertGiB(limits.memory_high_bytes, 4.7)
        self.assertGiB(limits.memory_max_bytes, 5.7)
        self.assertEqual(limits.memory_swap_max_bytes, 2 * GIB)

    def test_live_cap_refuses_with_shortfall(self):
        # scope_phys = min(7.95, 12.5-10.3-1.0) = 1.2 ; floor 5.0 ; 3.8 short
        refusal = self._limits(12.5)
        self.assertIsInstance(refusal, self.guard.ScopeRefusal)
        self.assertFalse(refusal.ok)
        self.assertGiB(refusal.scope_phys_bytes, 1.2)
        self.assertGiB(refusal.required_floor_bytes, 5.0)
        self.assertGiB(refusal.shortfall_bytes, 3.8)
        self.assertAlmostEqual(refusal.shortfall_gib, 3.8, delta=1e-6)
        # The refusal names the shortfall in bytes and GiB.
        self.assertIn("3.800 GiB", refusal.reason)
        self.assertIn(str(refusal.shortfall_bytes), refusal.reason)
        self.assertIn("floor", refusal.reason)

    def test_gtt_charged_shifts_both_limits(self):
        # scope_phys 5.7 ; High 5.7-1.0+10.3 = 15.0 ; Max 5.7+10.3 = 16.0
        limits = self._limits(17.0, gtt_charged=True)
        self.assertIsInstance(limits, self.guard.ScopeLimits)
        self.assertTrue(limits.gtt_charged)
        self.assertGiB(limits.scope_phys_bytes, 5.7)
        self.assertGiB(limits.memory_high_bytes, 15.0)
        self.assertGiB(limits.memory_max_bytes, 16.0)

    def test_gtt_charged_preserves_high_max_gap(self):
        # Neon R4 Micro-Fix #1: MemoryHigh == MemoryMax - margin, exactly.
        limits = self._limits(17.0, gtt_charged=True)
        self.assertEqual(
            limits.memory_max_bytes - limits.memory_high_bytes, int(MARGIN_GIB * GIB)
        )

    def test_default_margin_is_one_gib(self):
        self.assertEqual(
            self._limits(17.0).memory_high_bytes,
            self._limits(17.0, margin=GIB).memory_high_bytes,
        )
        self.assertGiB(self._limits(17.0).memory_high_bytes, 4.7)

    def test_swap_max_override(self):
        limits = self._limits(17.0, swap_max=0)
        self.assertEqual(limits.memory_swap_max_bytes, 0)

    def test_scope_phys_below_or_equal_margin_refused(self):
        # scope_phys < margin cannot pass the floor check (anon+hot+margin >= margin).
        below = self.guard.scope_limits(
            int(0.5 * GIB), 0, int(20 * GIB), 0, 0, margin=GIB
        )
        self.assertIsInstance(below, self.guard.ScopeRefusal)
        self.assertFalse(below.ok)
        self.assertGiB(below.shortfall_bytes, 0.5)

        # scope_phys == margin with anon=hot=0 would yield MemoryHigh=0 (throttling
        # every allocation under cgroup v2) and is also refused.
        equal = self.guard.scope_limits(
            int(1 * GIB), 0, int(20 * GIB), 0, 0, margin=GIB
        )
        self.assertIsInstance(equal, self.guard.ScopeRefusal)
        self.assertFalse(equal.ok)
        self.assertIn("MemoryHigh=0", equal.reason)

    def test_rejects_negative_and_non_finite(self):
        guard = self.guard
        with self.assertRaises(ValueError):
            guard.scope_limits(-1, 0, 0, 0, 0)
        with self.assertRaises(ValueError):
            guard.scope_limits(1, 0, float("nan"), 0, 0)
        with self.assertRaises(ValueError):
            guard.scope_limits(1, 0, 0, 0, 0, margin=-1)
        with self.assertRaises(TypeError):
            guard.scope_limits("18", 0, 0, 0, 0)


class TestCalibrationLimits(_NoSubprocessMixin, _GiBAssertions, unittest.TestCase):
    def test_calibration_shape(self):
        limits = _guard().calibration_limits(int(UMA_GIB * GIB))
        self.assertIsNone(limits.memory_high_bytes)
        self.assertGiB(limits.memory_max_bytes, 18.25)
        self.assertEqual(limits.memory_swap_max_bytes, 2 * GIB)
        self.assertGiB(limits.scope_phys_bytes, 18.25)
        self.assertFalse(limits.gtt_charged)
        self.assertTrue(limits.ok)

    def test_calibration_swap_override(self):
        limits = _guard().calibration_limits(int(UMA_GIB * GIB), swap_max=4 * GIB)
        self.assertEqual(limits.memory_swap_max_bytes, 4 * GIB)


class TestForcedLimits(_NoSubprocessMixin, _GiBAssertions, unittest.TestCase):
    """--force must keep numeric MemoryHigh/MemoryMax derived from live memory."""

    def _args(self, live_gib):
        return (
            int(UMA_GIB * GIB), int(GTT_GIB * GIB), None if live_gib is None else int(live_gib * GIB),
            int(ANON_GIB * GIB), int(HOT_GIB * GIB),
        )

    def test_forced_limits_hold_non_gtt_bytes_only_like_a_passing_scope(self):
        # live 12.5 GiB: scope_phys = 12.5-10.3-1.0 = 1.2 < floor 5.0, so the
        # scope is raised to the floor (max 5.0, high 4.0), never to ~11 GiB.
        limits = _guard().forced_limits(*self._args(12.5))
        self.assertTrue(limits.ok)
        self.assertTrue(limits.forced)
        self.assertFalse(limits.memory_high_unbounded)
        self.assertGiB(limits.memory_max_bytes, 5.0)
        self.assertGiB(limits.memory_high_bytes, 4.0)
        self.assertGiB(limits.scope_phys_bytes, 1.2)
        self.assertGiB(limits.forced_shortfall_bytes, 3.8)

    def test_forced_limits_equal_the_passing_scope_when_the_gate_would_pass(self):
        guard = _guard()
        passing = guard.scope_limits(*self._args(20.0))
        forced = guard.forced_limits(*self._args(20.0))
        self.assertEqual(forced.memory_max_bytes, passing.memory_max_bytes)
        self.assertEqual(forced.memory_high_bytes, passing.memory_high_bytes)
        self.assertEqual(forced.forced_shortfall_bytes, 0)

    def test_forced_limits_are_far_below_live_memory_when_gtt_is_large(self):
        # Regression: 18.18 GiB live must not give a ~17 GiB cap (that never
        # trips before the system OOM); it is bounded by the floor.
        limits = _guard().forced_limits(*self._args(18.18))
        self.assertLess(limits.memory_max_bytes, 9 * GIB)

    def test_forced_limits_when_mem_available_is_unreadable_use_uma_only(self):
        limits = _guard().forced_limits(*self._args(None))
        self.assertFalse(limits.memory_high_unbounded)
        self.assertGiB(limits.memory_max_bytes, 18.25 - 10.3)
        self.assertGiB(limits.memory_high_bytes, 18.25 - 10.3 - 1.0)

    def test_forced_limits_shift_by_gtt_when_charged(self):
        limits = _guard().forced_limits(*self._args(12.5), gtt_charged=True)
        self.assertGiB(limits.memory_max_bytes, 5.0 + GTT_GIB)
        self.assertGiB(limits.memory_high_bytes, 4.0 + GTT_GIB)

    def test_forced_limits_never_render_infinity(self):
        guard = _guard()
        for live in (3.0, 12.5, 40.0, None):
            limits = guard.forced_limits(*self._args(live))
            cmd = guard.build_guarded_command(["llama-server"], limits, use_systemd=True)
            self.assertNotIn("MemoryHigh=infinity", cmd.argv, live)
            self.assertTrue(any(a.startswith("MemoryHigh=") and a[11:].isdigit() for a in cmd.argv))
            self.assertGreater(limits.memory_high_bytes, 0)

    def test_calibration_is_the_only_unbounded_scope(self):
        limits = _guard().calibration_limits(int(UMA_GIB * GIB))
        self.assertTrue(limits.memory_high_unbounded)
        self.assertFalse(limits.forced)


class TestSystemdProbe(_NoSubprocessMixin, unittest.TestCase):
    def test_injected_probe_true_and_false(self):
        guard = _guard()
        self.assertTrue(guard.systemd_run_available(lambda: True))
        self.assertFalse(guard.systemd_run_available(lambda: False))

    def test_probe_exception_is_unavailable(self):
        def boom():
            raise RuntimeError("no dbus")

        self.assertFalse(_guard().systemd_run_available(boom))

    def test_default_probe_uses_systemd_run(self):
        guard = _guard()
        completed = mock.Mock(returncode=0)
        with mock.patch.object(guard.subprocess, "run", return_value=completed) as run:
            self.assertTrue(guard.systemd_run_available())
        argv = run.call_args.args[0]
        self.assertEqual(argv[:4], ["systemd-run", "--user", "--scope", "--quiet"])
        self.assertEqual(argv[-1], "true")
        self.assertIs(run.call_args.kwargs.get("check"), False)

    def test_default_probe_failure_is_false(self):
        guard = _guard()
        with mock.patch.object(
            guard.subprocess, "run", return_value=mock.Mock(returncode=1)
        ):
            self.assertFalse(guard.systemd_run_available())
        with mock.patch.object(guard.subprocess, "run", side_effect=FileNotFoundError):
            self.assertFalse(guard.systemd_run_available())


class TestBuildGuardedCommand(_NoSubprocessMixin, _GiBAssertions, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.guard = _guard()
        self.limits = self.guard.scope_limits(
            int(UMA_GIB * GIB),
            int(GTT_GIB * GIB),
            int(17.0 * GIB),
            int(ANON_GIB * GIB),
            int(HOT_GIB * GIB),
        )

    def test_systemd_argv_shape(self):
        command = self.guard.build_guarded_command(
            ["llama-server", "-m", "model.gguf"],
            self.limits,
            use_systemd=True,
            scope_name="qwen4-scope",
        )
        self.assertTrue(command.systemd_used)
        self.assertIsNone(command.fallback_reason)
        self.assertEqual(
            list(command.argv),
            [
                "systemd-run", "--user", "--scope", "--quiet",
                "--unit", "qwen4-scope",
                "-p", f"MemoryHigh={self.limits.memory_high_bytes}",
                "-p", f"MemoryMax={self.limits.memory_max_bytes}",
                "-p", f"MemorySwapMax={2 * GIB}",
                "-p", "OOMPolicy=kill",
                "--",
                "sh", "-c",
                'echo 1000 > /proc/self/oom_score_adj && exec "$@"',
                "sh", "llama-server", "-m", "model.gguf",
            ],
        )

    def test_argv_is_returned_as_plain_list(self):
        argv = self.guard.build_guarded_argv(
            ["llama-server"], self.limits, use_systemd=True
        )
        self.assertIsInstance(argv, list)
        self.assertEqual(argv[0], "systemd-run")
        self.assertEqual(
            argv,
            list(
                self.guard.build_guarded_command(
                    ["llama-server"], self.limits, use_systemd=True
                ).argv
            ),
        )

    def test_byte_integers_are_rendered(self):
        argv = self.guard.build_guarded_argv(
            ["llama-server"], self.limits, use_systemd=True
        )
        properties = {argv[i + 1] for i, item in enumerate(argv) if item == "-p"}
        self.assertIn(f"MemoryHigh={self.limits.memory_high_bytes}", properties)
        self.assertIn(f"MemoryMax={self.limits.memory_max_bytes}", properties)
        self.assertIn(f"MemorySwapMax={2 * GIB}", properties)
        for entry in properties:
            if entry.startswith("Memory"):
                value = entry.split("=", 1)[1]
                self.assertTrue(value.isdigit(), entry)  # bare bytes, no "GiB"
        # The numeric values really are ~the GiB figures from section 7.1.
        self.assertBytes(self.limits.memory_high_bytes, 4.7)
        self.assertBytes(self.limits.memory_max_bytes, 5.7)

    def test_calibration_renders_infinity(self):
        limits = self.guard.calibration_limits(int(UMA_GIB * GIB))
        argv = self.guard.build_guarded_argv(["llama-server"], limits, use_systemd=True)
        self.assertIn("MemoryHigh=infinity", argv)
        self.assertIn(f"MemoryMax={limits.memory_max_bytes}", argv)

    def test_path_with_spaces_is_one_element(self):
        model = "/run/media/user/ADATA SC610/models/foo.gguf"
        template = "a b c.jinja"
        argv = self.guard.build_guarded_argv(
            ["llama-server", "-m", model, "--chat-template-file", template],
            self.limits,
            use_systemd=True,
        )
        # No shell string was built: each path stays exactly one argv element,
        # unquoted and unsplit.
        self.assertEqual(argv.count(model), 1)
        self.assertEqual(argv.count(template), 1)
        self.assertNotIn(f"'{model}'", argv)
        self.assertNotIn(f'"{model}"', argv)
        script = argv[argv.index("-c") + 1]
        self.assertIn('exec "$@"', script)
        self.assertNotIn(model, script)
        # The $0 placeholder precedes the child argv for exec "$@".
        self.assertEqual(argv[argv.index(script) + 1], "sh")
        self.assertEqual(argv[argv.index(script) + 2], "llama-server")

    def test_scope_name_and_oom_policy_toggles(self):
        without = self.guard.build_guarded_argv(
            ["x"], self.limits, use_systemd=True, enable_oom_policy=False
        )
        self.assertNotIn("OOMPolicy=kill", without)
        self.assertNotIn("--unit", without)
        with_name = self.guard.build_guarded_argv(
            ["x"], self.limits, use_systemd=True, scope_name="unit-1"
        )
        self.assertIn("--unit", with_name)
        self.assertEqual(with_name[with_name.index("--unit") + 1], "unit-1")

    def test_oom_score_adj_is_configurable(self):
        argv = self.guard.build_guarded_argv(
            ["x"], self.limits, use_systemd=True, oom_score_adj=500
        )
        script = argv[argv.index("-c") + 1]
        self.assertIn("echo 500 > /proc/self/oom_score_adj", script)
        self.assertIn("&&", script)

    def test_fallback_without_systemd(self):
        command = self.guard.build_guarded_command(
            ["llama-server", "-m", "model.gguf"], self.limits, use_systemd=False
        )
        self.assertFalse(command.systemd_used)
        self.assertIsNotNone(command.fallback_reason)
        self.assertIn("systemd-run", command.fallback_reason)
        self.assertNotIn("systemd-run", list(command.argv))
        self.assertEqual(
            list(command.argv),
            [
                "sh", "-c",
                'echo 1000 > /proc/self/oom_score_adj && exec "$@"',
                "sh", "llama-server", "-m", "model.gguf",
            ],
        )

    def test_default_use_systemd_probes_and_honours_result(self):
        with mock.patch.object(
            self.guard, "systemd_run_available", return_value=False
        ) as probe:
            command = self.guard.build_guarded_command(["x"], self.limits)
        probe.assert_called_once_with()
        self.assertFalse(command.systemd_used)
        with mock.patch.object(self.guard, "systemd_run_available", return_value=True):
            command = self.guard.build_guarded_command(["x"], self.limits)
        self.assertTrue(command.systemd_used)
        self.assertEqual(command.argv[0], "systemd-run")

    def test_refusal_cannot_be_built(self):
        refusal = self.guard.scope_limits(
            int(UMA_GIB * GIB),
            int(GTT_GIB * GIB),
            int(12.5 * GIB),
            int(ANON_GIB * GIB),
            int(HOT_GIB * GIB),
        )
        self.assertIsInstance(refusal, self.guard.ScopeRefusal)
        with self.assertRaises(ValueError):
            self.guard.build_guarded_argv(["x"], refusal, use_systemd=True)

    def test_rejects_bad_argv(self):
        guard = self.guard
        with self.assertRaises(ValueError):
            guard.build_guarded_argv([], self.limits, use_systemd=True)
        with self.assertRaises(TypeError):
            guard.build_guarded_argv("llama-server", self.limits, use_systemd=True)
        with self.assertRaises(TypeError):
            guard.build_guarded_argv(["x", 3], self.limits, use_systemd=True)
        with self.assertRaises(ValueError):
            guard.build_guarded_argv(
                ["x"], self.limits, use_systemd=True, oom_score_adj=1001
            )
        with self.assertRaises(TypeError):
            guard.build_guarded_argv(
                ["x"], self.limits, use_systemd=True, oom_score_adj=True
            )


class TestImportPurity(unittest.TestCase):
    """Importing the module must not read files, ``/proc`` or run anything."""

    def test_module_body_is_declarations_only(self):
        tree = ast.parse(LAUNCH_GUARD_SCRIPT.read_text(encoding="utf-8"))
        allowed = (
            ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign,
            ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef,
        )
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # module docstring
            self.assertIsInstance(
                node, allowed, f"unexpected import-time statement: {ast.dump(node)}"
            )

    def test_import_does_no_io(self):
        # Warm the dependency cache first so the sandboxed exec below cannot
        # attribute an import-machinery file read to the module under test.
        _guard()
        source = LAUNCH_GUARD_SCRIPT.read_text(encoding="utf-8")
        code = compile(source, str(LAUNCH_GUARD_SCRIPT), "exec")
        module = type(sys)("launch_guard_import_probe")
        module.__file__ = str(LAUNCH_GUARD_SCRIPT)
        # dataclasses resolves cls.__module__ through sys.modules, so the probe
        # module must be registered before exec (Python 3.14+).
        sys.modules[module.__name__] = module
        self.addCleanup(sys.modules.pop, module.__name__, None)

        def no_io(*args, **kwargs):
            raise AssertionError(f"import-time I/O: {args!r}")

        with mock.patch("builtins.open", side_effect=no_io), mock.patch.object(
            subprocess, "run", side_effect=no_io
        ), mock.patch.object(subprocess, "Popen", side_effect=no_io), mock.patch.object(
            Path, "read_text", side_effect=no_io
        ), mock.patch.object(
            Path, "read_bytes", side_effect=no_io
        ):
            exec(code, module.__dict__)

        self.assertEqual(module.GIB, GIB)
        # The probe is a callable, not a result computed at import.
        self.assertTrue(callable(module.systemd_run_available))
        # And the pure functions work after the sandboxed import.
        result = module.scope_limits(int(UMA_GIB * GIB), 0, int(20 * GIB), 0, 0)
        self.assertIsInstance(result, module.ScopeLimits)


class TestPlanVectors(_GiBAssertions, unittest.TestCase):
    """One end-to-end assertion per row of the plan's WP-M4 test table."""

    def test_qwen4_uma_binds(self):
        guard = _guard()
        limits = guard.scope_limits(
            int(18.25 * GIB), int(10.3 * GIB), int(20.0 * GIB),
            int(0.5 * GIB), int(3.5 * GIB),
        )
        self.assertGiB(limits.memory_high_bytes, 6.95)
        self.assertGiB(limits.memory_max_bytes, 7.95)
        self.assertEqual(limits.memory_swap_max_bytes, 2 * GIB)

    def test_qwen4_live_binds(self):
        guard = _guard()
        limits = guard.scope_limits(
            int(18.25 * GIB), int(10.3 * GIB), int(17.0 * GIB),
            int(0.5 * GIB), int(3.5 * GIB),
        )
        self.assertGiB(limits.memory_high_bytes, 4.7)
        self.assertGiB(limits.memory_max_bytes, 5.7)

    def test_qwen4_refuses_at_today_mem_available(self):
        guard = _guard()
        result = guard.scope_limits(
            int(18.25 * GIB), int(10.3 * GIB), int(12.5 * GIB),
            int(0.5 * GIB), int(3.5 * GIB),
        )
        self.assertIsInstance(result, guard.ScopeRefusal)
        self.assertGiB(result.shortfall_bytes, 3.8)

    def test_gtt_charged_matches_section_7_1_comment(self):
        guard = _guard()
        limits = guard.scope_limits(
            int(18.25 * GIB), int(10.3 * GIB), int(17.0 * GIB),
            int(0.5 * GIB), int(3.5 * GIB), gtt_charged=True,
        )
        self.assertGiB(limits.memory_max_bytes, 16.0)
        self.assertGiB(limits.memory_high_bytes, 15.0)
        self.assertTrue(
            math.isclose(
                limits.memory_high_bytes,
                limits.memory_max_bytes - int(MARGIN_GIB * GIB),
                abs_tol=1,
            )
        )


if __name__ == "__main__":
    unittest.main()
