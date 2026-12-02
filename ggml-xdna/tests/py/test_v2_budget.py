"""Unit tests for WP-07, ``scripts/v2_budget.py`` (plan sections 4 and 5).

Every numeric expectation is derived by hand from the plan's formulas; the
derivation sits next to the assertion so a drift in the constant is visible.

Reference budget (plan section 4, 27B):

    RAM:  15.65 weights + R + 1.65 (KV@8k + state + compute) + 3.5 floor
          + 1.0 margin <= 22.75 GiB        =>  R <= 0.95 GiB
    with vk_prealloc 0.2 and activations 0.07:
          0.95 - 0.20 - 0.07 = 0.68 GiB

Reference README point (plan section 5, WP-07):

    t_gpu = 36/3.36 = 10.714, t_host = 29/2.37 = 12.236, f = 0.2
    speedup = 22.95 / (10.714 + 0.8*12.236) = 22.95/20.503 = 1.1194

Stdlib only, no I/O, no import of ``cohercer.py``.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
import unittest
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"
BUDGET_SCRIPT = SCRIPTS_DIR / "v2_budget.py"

GIB = 1024 ** 3

RAM_TOTAL_GIB = 22.75
GTT_CAP_GIB = 11.38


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


def _budget():
    return _load_module("v2_budget", BUDGET_SCRIPT)


def _imports_of(source: str) -> set[str]:
    """Top-level module names imported by ``source``, read from its AST."""
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module.split(".")[0])
    return names


def _max_replica_gib(budget, **kwargs) -> float:
    """Largest replica that still fits, by bisection on the monotone ``fits``."""
    lo, hi = 0.0, RAM_TOTAL_GIB
    if budget.fits(replica=hi * GIB, **kwargs)[0]:
        return hi
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if budget.fits(replica=mid * GIB, **kwargs)[0]:
            lo = mid
        else:
            hi = mid
    return lo


class TestConstants(unittest.TestCase):
    def test_other_floor(self):
        self.assertEqual(_budget().other_floor_gib(), 3.5)

    def test_default_floor_and_margin(self):
        # No floor/margin arguments => the plan constants 3.5 + 1.0 = 4.5 GiB,
        # so a 4.5 GiB pool on an empty machine has exactly zero slack.
        ok, slack = _budget().fits(ram_total=4.5 * GIB, gtt_cap=0.0)
        self.assertTrue(ok)
        self.assertAlmostEqual(slack, 0.0, delta=1e-9)


class TestFits(unittest.TestCase):
    def setUp(self):
        self.budget = _budget()

    def test_27b_replica_budget(self):
        # 22.75 - 15.65 weights - 1.65 (KV@8k + state + compute) - 3.5 - 1.0 = 0.95
        kwargs = dict(
            ram_total=RAM_TOTAL_GIB * GIB,
            gtt_cap=GTT_CAP_GIB * GIB,
            host_bytes=15.65 * GIB,
            gtt_bytes=0.0,
            kv=0.5 * GIB,
            compute=1.15 * GIB,
            vk_prealloc=0.0,
            other_floor=3.5,
            margin=1.0,
        )
        r_max = _max_replica_gib(self.budget, **kwargs)
        self.assertAlmostEqual(r_max, 0.95, delta=1e-6)

        ok, slack = self.budget.fits(replica=0.94 * GIB, **kwargs)
        self.assertTrue(ok)
        self.assertAlmostEqual(slack, 0.01, delta=1e-6)

        ok, _ = self.budget.fits(replica=0.96 * GIB, **kwargs)
        self.assertFalse(ok)

    def test_27b_with_vk_prealloc_and_activations(self):
        # 0.95 - 0.20 private context - 0.07 activation buffers = 0.68
        kwargs = dict(
            ram_total=RAM_TOTAL_GIB * GIB,
            gtt_cap=GTT_CAP_GIB * GIB,
            host_bytes=15.65 * GIB,
            gtt_bytes=0.0,
            kv=0.5 * GIB,
            compute=(1.15 + 0.07) * GIB,
            vk_prealloc=0.20 * GIB,
            other_floor=3.5,
            margin=1.0,
        )
        r_max = _max_replica_gib(self.budget, **kwargs)
        self.assertAlmostEqual(r_max, 0.68, delta=1e-6)

    def test_replica_charged_to_both_ram_and_gtt(self):
        # RAM alone would allow 8 GiB; the GTT cap is what refuses.
        ok, slack = self.budget.fits(
            ram_total=32.0 * GIB,
            gtt_cap=4.0 * GIB,
            host_bytes=0.0,
            gtt_bytes=0.0,
            replica=5.0 * GIB,
            other_floor=0.0,
            margin=0.0,
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(slack, -1.0, delta=1e-9)

    def test_inkling_does_not_fit(self):
        # 11.9 RSS + 6.85 GTT + 3.5 floor + 1.0 margin = 23.25 > 22.75 => -0.50
        ok, slack = self.budget.fits(
            ram_total=RAM_TOTAL_GIB * GIB,
            gtt_cap=GTT_CAP_GIB * GIB,
            host_bytes=11.9 * GIB,
            gtt_bytes=6.85 * GIB,
            other_floor=3.5,
            margin=1.0,
        )
        self.assertFalse(ok)
        self.assertAlmostEqual(slack, -0.50, delta=1e-9)

    def test_9b_at_ngl_99_fits(self):
        # 5.230 weights + 0.60 compute + 0.25 KV@8k + 0.05 state = 6.13 GiB,
        # all in GTT. RAM 6.13 + 4.5 = 10.63; GTT 11.38 - 6.13 = 5.25 slack.
        ok, slack = self.budget.fits(
            ram_total=RAM_TOTAL_GIB * GIB,
            gtt_cap=GTT_CAP_GIB * GIB,
            host_bytes=0.0,
            gtt_bytes=(5.230 + 0.60 + 0.25 + 0.05) * GIB,
            other_floor=3.5,
            margin=1.0,
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(slack, 5.25, delta=0.06)

    def test_defaults_are_the_plan_constants(self):
        # RAM slack 22.75 - 4.5 = 18.25, but GTT is empty and caps at 11.38,
        # so the returned slack is the tighter one: 11.38 GiB.
        ok, slack = self.budget.fits(
            ram_total=RAM_TOTAL_GIB * GIB, gtt_cap=GTT_CAP_GIB * GIB
        )
        self.assertTrue(ok)
        self.assertAlmostEqual(slack, GTT_CAP_GIB, delta=1e-9)

    def test_rejects_negative_and_non_finite_inputs(self):
        for name, value in (("host_bytes", -1), ("gtt_bytes", float("nan")),
                            ("replica", float("inf")), ("margin", -0.1)):
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.budget.fits(ram_total=1, gtt_cap=1, **{name: value})


class TestPrefillModel(unittest.TestCase):
    def setUp(self):
        self.budget = _budget()

    def test_zero_co_fraction_is_identity(self):
        self.assertEqual(
            self.budget.whole_model_prefill_speedup(10.71, 12.24, 0.0), 1.0
        )

    def test_readme_27b_point(self):
        # Plan WP-07 gives the point as times: t_gpu 36/3.36, t_host 29/2.37, f 0.2.
        # speedup = 22.95 / (10.714 + 0.8*12.236) = 22.95/20.503 = 1.1194
        got = self.budget.whole_model_prefill_speedup(36 / 3.36, 29 / 2.37, 0.2)
        self.assertAlmostEqual(got, 1.12, delta=0.01)
        self.assertAlmostEqual(got, 1.1194, delta=1e-3)

        # The rounded times in the plan text give the same number.
        rounded = self.budget.whole_model_prefill_speedup(10.71, 12.24, 0.2)
        self.assertAlmostEqual(rounded, 1.12, delta=0.01)

    def test_full_co_fraction(self):
        # f=1 removes host time entirely.
        got = self.budget.whole_model_prefill_speedup(10.0, 10.0, 1.0)
        self.assertAlmostEqual(got, 2.0, delta=1e-12)

    def test_monotone_in_co_fraction(self):
        prev = 0.0
        for i in range(11):
            got = self.budget.whole_model_prefill_speedup(10.0, 10.0, i / 10)
            self.assertGreater(got, prev)
            prev = got

    def test_rejects_out_of_range_fraction(self):
        for bad in (-0.01, 1.01):
            with self.assertRaises(ValueError):
                self.budget.whole_model_prefill_speedup(10.0, 10.0, bad)

    def test_zero_inputs_are_safe(self):
        self.assertEqual(self.budget.whole_model_prefill_speedup(0.0, 0.0, 0.5), 1.0)


class TestChooseNglReplica(unittest.TestCase):
    def setUp(self):
        self.budget = _budget()
        self.rates = {"gpu": 1.0, "npu": 0.5, "co": 0.5}

    def test_unconstrained_puts_everything_on_gpu(self):
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.25 * GIB,
            n_layers=8,
            rates=self.rates,
            caps={"ram_total": 256 * GIB, "gtt_cap": 256 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (8, 0))
        self.assertEqual(est, 1.0)

    def test_gtt_cap_binds_without_replica(self):
        # gtt_cap 4 GiB, 1 GiB/layer => ngl 4; a replica would push past the cap.
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.25 * GIB,
            n_layers=8,
            rates=self.rates,
            caps={"ram_total": 256 * GIB, "gtt_cap": 4 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (4, 0))
        self.assertEqual(est, 1.0)

    def test_replicas_trade_against_gpu_layers(self):
        # gtt_cap 4.5 GiB. ngl=4,r=2: GTT 4 + 0.5 fits.
        #   time = 4/1 + 4/0.5 - 2*0.25*(1/0.5 - 1/1) = 4 + 8 - 0.5 = 11.5
        # ngl=5 needs 5 GiB: refused. ngl=3,r=5: 3 + 10 - 1.25 = 11.75.
        # best replica-free = ngl 4, time 12 => est 12/11.5 = 1.04348.
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.25 * GIB,
            n_layers=8,
            rates=self.rates,
            caps={"ram_total": 256 * GIB, "gtt_cap": 4.5 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (4, 2))
        self.assertAlmostEqual(est, 12 / 11.5, delta=1e-12)

    def test_slow_gpu_sends_layers_to_npu_and_replicates(self):
        # r_gpu 0.1: 10 time units per GPU layer. ngl=0, 4 layers at r_npu 1.0 => 4.
        # All four replicas: 4*0.25*(1/1 - 1/2) = 0.5 => 3.5. est 4/3.5.
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.25 * GIB,
            n_layers=4,
            rates={"gpu": 0.1, "npu": 1.0, "co": 1.0},
            caps={"ram_total": 256 * GIB, "gtt_cap": 256 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (0, 4))
        self.assertAlmostEqual(est, 4 / 3.5, delta=1e-12)

    def test_replicas_only_on_host_layers(self):
        # gtt_cap 4.4 GiB => ngl 4 leaves GTT room for one 0.25 GiB replica:
        #   time 12 - 0.25 = 11.75. ngl 5 needs 5 GiB and is refused.
        # ngl 3 with all 5 host layers replicated also gives 11.75, and the
        # tie rule prefers more GPU layers, so (4, 1) wins.
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.25 * GIB,
            n_layers=8,
            rates=self.rates,
            caps={"ram_total": 256 * GIB, "gtt_cap": 4.4 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (4, 1))
        self.assertLessEqual(replica_layers, 8 - ngl)
        self.assertAlmostEqual(est, 12 / 11.75, delta=1e-12)

    def test_no_fit_returns_zeroes(self):
        self.assertEqual(
            self.budget.choose_ngl_replica(
                per_layer_bytes=1 * GIB,
                ffn_up_bytes_per_layer=0.25 * GIB,
                n_layers=4,
                rates=self.rates,
                caps={"ram_total": 1 * GIB, "gtt_cap": 1 * GIB},
            ),
            (0, 0, 0.0),
        )

    def test_zero_ffn_up_bytes_means_no_gain(self):
        ngl, replica_layers, est = self.budget.choose_ngl_replica(
            per_layer_bytes=1 * GIB,
            ffn_up_bytes_per_layer=0.0,
            n_layers=4,
            rates=self.rates,
            caps={"ram_total": 256 * GIB, "gtt_cap": 2 * GIB},
        )
        self.assertEqual((ngl, replica_layers), (2, 0))
        self.assertEqual(est, 1.0)

    def test_rejects_bad_arguments(self):
        caps = {"ram_total": 256 * GIB, "gtt_cap": 256 * GIB}
        with self.assertRaises(ValueError):
            self.budget.choose_ngl_replica(1 * GIB, 0.25 * GIB, 0, self.rates, caps)
        with self.assertRaises(ValueError):
            self.budget.choose_ngl_replica(
                1 * GIB, 0.25 * GIB, 4, {"gpu": 1.0, "npu": 0.0, "co": 1.0}, caps
            )
        with self.assertRaises(KeyError):
            self.budget.choose_ngl_replica(
                1 * GIB, 0.25 * GIB, 4, {"gpu": 1.0}, caps
            )


class TestPurity(unittest.TestCase):
    def setUp(self):
        self.imports = _imports_of(BUDGET_SCRIPT.read_text(encoding="utf-8"))

    def test_imports_only_stdlib_typing(self):
        self.assertEqual(self.imports, {"__future__", "typing", "math"})

    def test_does_not_import_cohercer(self):
        self.assertNotIn("cohercer", " ".join(sorted(self.imports)))

    def test_exposes_no_io_modules(self):
        budget = _budget()
        for name in ("subprocess", "socket", "os", "shutil", "pathlib", "json"):
            self.assertFalse(
                hasattr(budget, name), f"v2_budget must not import {name}"
            )

    def test_contract_surface(self):
        budget = _budget()
        for name in (
            "other_floor_gib",
            "fits",
            "whole_model_prefill_speedup",
            "choose_ngl_replica",
        ):
            self.assertTrue(callable(getattr(budget, name)), name)


if __name__ == "__main__":
    unittest.main()
