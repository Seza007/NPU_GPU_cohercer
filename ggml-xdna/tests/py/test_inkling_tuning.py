"""Tests for the inkling-only serve/preflight tuning plumbing.

Covers:
  * neutral inkling preset defaults keep the llama-server command unchanged,
  * Qwen presets still produce the exact previous argv/env and reject the new
    inkling-only flags,
  * preset values flow into -t/-tb/-C/-Cr/--cpu-strict/-fa/-ub/-b and CLI flags
    override them,
  * ``--no-xdna`` / ``xdna=false`` drop GGML_BACKEND_PATH and GGML_XDNA_* from
    serve/preflight, report inherited env, and keep ``-dev Vulkan0``,
  * preflight models the same backend choice and ubatch,
  * doctor reports a disabled backend.

Stdlib-only and hardware-free: every host probe is patched.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

GGML_XDNA_ROOT = Path(__file__).resolve().parents[2]
COHERCER_SCRIPT = GGML_XDNA_ROOT / "scripts" / "cohercer.py"

TUNING_ENV = (
    "GGML_BACKEND_PATH",
    "GGML_XDNA_MODE",
    "GGML_XDNA_PROFILE",
    "GGML_XDNA_FAST_MATH",
    "GGML_XDNA_STATS",
    "GGML_XDNA_STATS_OUT",
    "GGML_XDNA_LOG_LEVEL",
    "GGML_XDNA_DISABLE",
    "GGML_XDNA_CLAIM_MUL_MAT_ID",
    "GGML_XDNA_ALLOW_T2",
    "LLAMA_CPP_DIR",
    "LLAMA_ARG_LOAD_MODE",
    "LLAMA_ARG_LAZY_MODE",
    "LLAMA_ARG_MLOCK",
    "LLAMA_ARG_MMAP",
    "LLAMA_ARG_DIO",
)


def _load_cohercer():
    name = "cohercer_cli"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, COHERCER_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {COHERCER_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _has_pair(argv: list[str], flag: str, value: str) -> bool:
    for idx in range(len(argv) - 1):
        if argv[idx] == flag and argv[idx + 1] == value:
            return True
    return False


class InklingTuningBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.coh = _load_cohercer()

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, {}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        for key in TUNING_ENV:
            os.environ.pop(key, None)

    def _build(self, preset: dict, tuning: dict, **overrides):
        kwargs = dict(
            llama_server="llama-server",
            model_path="m.gguf",
            backend_so="b.so",
            state_dir="/state",
            ngl=int(preset.get("ngl", 32)),
            ctx=int(preset.get("ctx", 1024)),
            kv_type=str(preset.get("kv_type", "q8_0")),
            profile=str(preset.get("profile", "auto")),
            ubatch=tuning["ubatch"],
            batch=tuning["batch"],
            threads=tuning["threads"],
            threads_batch=tuning["threads_batch"],
            cpu_affinity=tuning["cpu_affinity"],
            flash_attn=tuning["flash_attn"],
            xdna=tuning["xdna"],
            moe=bool(preset.get("moe", False)),
            fit=preset.get("fit"),
        )
        kwargs.update(overrides)
        return self.coh.build_serve_command(**kwargs)

    def _dry_run(
        self,
        serve_args: list[str],
        preset_key: str = "inkling",
        preset_overrides: dict | None = None,
        mem_available_bytes: int = int(17.5 * 1024**3),
        systemd_available: bool = True,
    ) -> tuple[int, dict, str]:
        preset = dict(self.coh.PRESETS[preset_key])
        if preset_overrides:
            preset.update(preset_overrides)
        out, err = io.StringIO(), io.StringIO()
        with (
            mock.patch.dict(self.coh.PRESETS, {preset_key: preset}),
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(None, None)),
            mock.patch.object(self.coh, "read_mem_available_bytes", return_value=mem_available_bytes),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=systemd_available),
            mock.patch.object(self.coh, "probe_systemd_inhibit", return_value=False),
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
        ):
            rc = self.coh.main(
                ["serve", "--preset", preset_key, "--dry-run", "--json", *serve_args]
            )
        return rc, (json.loads(out.getvalue()) if rc == 0 else {}), err.getvalue()

    def _preflight(
        self,
        args: list[str],
        preset_overrides: dict | None = None,
    ) -> tuple[int, dict, dict]:
        preset = dict(self.coh.PRESETS["inkling"])
        if preset_overrides:
            preset.update(preset_overrides)
        captured: dict = {}

        def _fake_run(model_path, **kwargs):
            captured.update(kwargs)
            return {
                "applicable": True, "fits": True, "selected_n": 0, "best_effort_n": 0,
                "notes": [], "warnings": [],
            }

        out = io.StringIO()
        with (
            mock.patch.dict(self.coh.PRESETS, {"inkling": preset}),
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "run_moe_preflight", side_effect=_fake_run),
            contextlib.redirect_stdout(out),
        ):
            rc = self.coh.main(["preflight", "--preset", "inkling", "--json", *args])
        return rc, json.loads(out.getvalue()), captured


class PresetContractTests(InklingTuningBase):
    def test_inkling_preset_declares_auto_physical_core_defaults(self) -> None:
        inkling = self.coh.PRESETS["inkling"]
        self.assertEqual(inkling["threads"], "auto")
        self.assertIsNone(inkling["threads_batch"])
        self.assertEqual(inkling["cpu_affinity"], "auto")
        self.assertEqual(inkling["ubatch"], 512)
        self.assertEqual(inkling["batch"], 2048)
        self.assertEqual(inkling["flash_attn"], "on")
        self.assertIs(inkling["xdna"], True)

    def test_qwen_presets_have_no_tuning_keys(self) -> None:
        # ``xdna`` is the only backend key a dense preset may carry: 9b is the
        # plain-Vulkan fast path and 9b-npu keeps the hybrid NPU demo.
        for key in ("threads", "threads_batch", "cpu_affinity", "ubatch", "batch",
                    "flash_attn", "load_mode", "lazy_mode", "no_repack"):
            for preset_key in ("27b", "9b", "9b-npu"):
                self.assertNotIn(key, self.coh.PRESETS[preset_key], f"{preset_key}.{key}")

    def test_inkling_default_uses_derived_physical_core_pinning(self) -> None:
        with mock.patch.object(
            self.coh,
            "derive_physical_core_affinity",
            return_value=(8, {"mask": "0xff", "strict": 1}),
        ):
            tuning = self.coh.resolve_serve_tuning(
                self.coh.build_parser().parse_args(["serve", "--preset", "inkling"]),
                self.coh.PRESETS["inkling"],
            )
        plan = self._build(self.coh.PRESETS["inkling"], tuning)
        argv = plan["argv"]
        self.assertTrue(_has_pair(argv, "-t", "8"))
        self.assertTrue(_has_pair(argv, "-C", "0xff"))
        self.assertTrue(_has_pair(argv, "--cpu-strict", "1"))
        for flag in ("-tb", "-Cr", "-Cb", "-Crb", "--cpu-strict-batch"):
            self.assertNotIn(flag, argv)
        self.assertTrue(_has_pair(argv, "-fa", "on"))
        self.assertTrue(_has_pair(argv, "-ub", "512"))
        self.assertTrue(_has_pair(argv, "-b", "2048"))
        self.assertTrue(_has_pair(argv, "-dev", "Vulkan0"))
        self.assertTrue(_has_pair(argv, "-fit", "off"))
        self.assertIn("GGML_BACKEND_PATH", plan["env"])
        self.assertEqual(plan["env"]["GGML_XDNA_CLAIM_MUL_MAT_ID"], "0")
        self.assertTrue(plan["xdna"])

    def test_inkling_dry_run_adds_guard_prefix_fit_off_and_claim_zero(self) -> None:
        rc, plan, err = self._dry_run([])
        self.assertEqual(rc, 0, err)
        argv = plan["argv"]
        self.assertEqual(argv[:4], ["systemd-run", "--user", "--scope", "--quiet"])
        self.assertTrue(any(arg.startswith("MemoryHigh=") for arg in argv))
        self.assertTrue(any(arg.startswith("MemoryMax=") for arg in argv))
        self.assertTrue(any(arg.startswith("MemorySwapMax=") for arg in argv))
        self.assertIn("OOMPolicy=kill", argv)
        self.assertTrue(_has_pair(argv, "-fit", "off"))
        self.assertEqual(plan["env"]["GGML_XDNA_CLAIM_MUL_MAT_ID"], "0")

    def test_inkling_falls_back_to_llama_defaults_when_topology_unavailable(self) -> None:
        with mock.patch.object(self.coh, "derive_physical_core_affinity", return_value=None):
            tuning = self.coh.resolve_serve_tuning(
                self.coh.build_parser().parse_args(["serve", "--preset", "inkling"]),
                self.coh.PRESETS["inkling"],
            )
        plan = self._build(self.coh.PRESETS["inkling"], tuning)
        argv = plan["argv"]
        for flag in ("-t", "-tb", "-C", "-Cr", "--cpu-strict", "-Cb", "-Crb",
                     "--cpu-strict-batch"):
            self.assertNotIn(flag, argv)
        self.assertTrue(_has_pair(argv, "-ub", "512"))
        self.assertTrue(plan["xdna"])


class PhysicalCoreTopologyTests(InklingTuningBase):
    @staticmethod
    def _make_fake_sysfs(root: Path, siblings_map: dict[int, str], offline: set[int] = frozenset()) -> None:
        for cpu_id, siblings in siblings_map.items():
            topo = root / f"cpu{cpu_id}" / "topology"
            topo.mkdir(parents=True, exist_ok=True)
            (topo / "thread_siblings_list").write_text(f"{siblings}\n", encoding="utf-8")
            if cpu_id in offline:
                (root / f"cpu{cpu_id}" / "online").write_text("0\n", encoding="utf-8")

    def test_parse_cpu_list(self) -> None:
        self.assertEqual(self.coh.parse_cpu_list("0,8\n"), {0, 8})
        self.assertEqual(self.coh.parse_cpu_list("0-3,8-9"), {0, 1, 2, 3, 8, 9})
        self.assertIsNone(self.coh.parse_cpu_list(""))
        self.assertIsNone(self.coh.parse_cpu_list("5-2"))
        self.assertIsNone(self.coh.parse_cpu_list("abc"))

    def test_8c_16t_topology_produces_8_threads_0xff(self) -> None:
        import tempfile
        siblings = {i: f"{i},{i + 8}" for i in range(8)}
        siblings.update({i + 8: f"{i},{i + 8}" for i in range(8)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_fake_sysfs(root, siblings)
            res = self.coh.derive_physical_core_affinity(root, allowed_cpus=set(range(16)))
        self.assertEqual(res, (8, {"mask": "0xff", "strict": 1}))

    def test_restricted_affinity_and_smt_only_cpus(self) -> None:
        import tempfile
        siblings = {i: f"{i},{i + 8}" for i in range(8)}
        siblings.update({i + 8: f"{i},{i + 8}" for i in range(8)})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_fake_sysfs(root, siblings)
            self.assertEqual(
                self.coh.derive_physical_core_affinity(root, allowed_cpus={2, 3, 10, 11}),
                (2, {"mask": "0xc", "strict": 1}),
            )
            self.assertEqual(
                self.coh.derive_physical_core_affinity(root, allowed_cpus={8, 9}),
                (2, {"mask": "0x300", "strict": 1}),
            )

    def test_unreadable_or_ambiguous_topology_returns_none(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing sysfs topology files
            self.assertIsNone(self.coh.derive_physical_core_affinity(root, allowed_cpus={0, 1}))
            # Ambiguous overlapping siblings
            self._make_fake_sysfs(root, {0: "0,8", 8: "8,9"})
            self.assertIsNone(self.coh.derive_physical_core_affinity(root, allowed_cpus={0, 8}))
            # CPU missing from its own siblings list
            self._make_fake_sysfs(root, {0: "1", 1: "1"})
            self.assertIsNone(self.coh.derive_physical_core_affinity(root, allowed_cpus={0, 1}))


class QwenCompatibilityTests(InklingTuningBase):
    def test_qwen_command_is_byte_identical(self) -> None:
        args = self.coh.build_parser().parse_args(["serve", "--preset", "27b"])
        tuning = self.coh.resolve_serve_tuning(args, self.coh.PRESETS["27b"])
        plan = self._build(self.coh.PRESETS["27b"], tuning, alias="qwen3.8-27b")
        self.assertEqual(plan["argv"], [
            "llama-server", "-m", "m.gguf", "-dev", "Vulkan0", "-ngl", "36", "-c", "16384",
            "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ub", "512", "-b", "2048",
            "-np", "1", "--host", "127.0.0.1", "--port", "8080", "--jinja", "--webui",
            "--alias", "qwen3.8-27b", "--reasoning-format", "deepseek",
        ])
        self.assertEqual(plan["env"], {
            "GGML_BACKEND_PATH": "b.so",
            "GGML_XDNA_MODE": "accel",
            "GGML_XDNA_PROFILE": "qwen38-27b",
            "GGML_XDNA_FAST_MATH": "1",
            "GGML_XDNA_STATS": "1",
            "GGML_XDNA_STATS_OUT": "/state/stats.json",
            "GGML_XDNA_LOG_LEVEL": "2",
        })

    def test_qwen_rejects_inkling_only_flags(self) -> None:
        parser = self.coh.build_parser()
        cases = (
            (["serve", "--preset", "27b", "--threads", "4"], "27b"),
            (["serve", "--preset", "9b", "--threads-batch", "4"], "9b"),
            (["serve", "--preset", "27b", "--cpu-mask", "F"], "27b"),
            (["serve", "--preset", "27b", "--cpu-range", "0-3"], "27b"),
            (["serve", "--preset", "27b", "--flash-attn", "off"], "27b"),
            (["serve", "--preset", "9b", "--no-xdna"], "9b"),
            (["serve", "--preset", "27b", "--xdna"], "27b"),
        )
        for argv, preset_key in cases:
            with self.subTest(argv=argv):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.resolve_serve_tuning(
                        parser.parse_args(argv), self.coh.PRESETS[preset_key]
                    )

    def test_qwen_keeps_general_ubatch_and_batch_flags(self) -> None:
        args = self.coh.build_parser().parse_args(
            ["serve", "--preset", "27b", "--ubatch", "256", "--batch", "1024"]
        )
        tuning = self.coh.resolve_serve_tuning(args, self.coh.PRESETS["27b"])
        self.assertEqual((tuning["ubatch"], tuning["batch"]), (256, 1024))
        plan = self._build(self.coh.PRESETS["27b"], tuning)
        self.assertTrue(_has_pair(plan["argv"], "-ub", "256"))
        self.assertTrue(_has_pair(plan["argv"], "-b", "1024"))


class InklingTuningResolutionTests(InklingTuningBase):
    def test_preset_tuning_reaches_the_command(self) -> None:
        preset = dict(self.coh.PRESETS["inkling"])
        preset.update({
            "threads": 4,
            "threads_batch": 6,
            "cpu_affinity": {"mask": "F0", "strict": 1, "batch_range": "0-3"},
            "ubatch": 128,
            "batch": 512,
            "flash_attn": "off",
        })
        tuning = self.coh.resolve_serve_tuning(
            self.coh.build_parser().parse_args(["serve", "--preset", "inkling"]), preset
        )
        self.assertEqual(
            (tuning["threads"], tuning["threads_batch"], tuning["ubatch"], tuning["batch"]),
            (4, 6, 128, 512),
        )
        self.assertEqual(tuning["flash_attn"], "off")
        plan = self._build(preset, tuning)
        argv = plan["argv"]
        self.assertTrue(_has_pair(argv, "-t", "4"))
        self.assertTrue(_has_pair(argv, "-tb", "6"))
        self.assertTrue(_has_pair(argv, "-C", "F0"))
        self.assertTrue(_has_pair(argv, "--cpu-strict", "1"))
        self.assertTrue(_has_pair(argv, "-Crb", "0-3"))
        self.assertTrue(_has_pair(argv, "-fa", "off"))
        self.assertTrue(_has_pair(argv, "-ub", "128"))
        self.assertTrue(_has_pair(argv, "-b", "512"))

    def test_cli_overrides_preset_tuning(self) -> None:
        preset = dict(self.coh.PRESETS["inkling"])
        preset.update({
            "threads": 2,
            "threads_batch": 3,
            "cpu_affinity": {"mask": "F"},
            "ubatch": 128,
            "batch": 256,
            "flash_attn": "off",
        })
        args = self.coh.build_parser().parse_args([
            "serve", "--preset", "inkling",
            "--threads", "8", "--threads-batch", "9",
            "--cpu-range", "2-5", "--cpu-strict", "0",
            "--ubatch", "64", "--batch", "128",
            "--flash-attn", "auto", "--no-xdna",
        ])
        tuning = self.coh.resolve_serve_tuning(args, preset)
        self.assertEqual(
            (tuning["threads"], tuning["threads_batch"], tuning["ubatch"], tuning["batch"]),
            (8, 9, 64, 128),
        )
        self.assertEqual(tuning["flash_attn"], "auto")
        self.assertFalse(tuning["xdna"])
        # Preset mask stays; CLI range is merged in.
        self.assertEqual(tuning["cpu_affinity"], {"mask": "F", "range": "2-5", "strict": 0})
        plan = self._build(preset, tuning)
        self.assertTrue(_has_pair(plan["argv"], "-t", "8"))
        self.assertTrue(_has_pair(plan["argv"], "-tb", "9"))
        self.assertTrue(_has_pair(plan["argv"], "-Cr", "2-5"))
        self.assertTrue(_has_pair(plan["argv"], "--cpu-strict", "0"))
        self.assertTrue(_has_pair(plan["argv"], "-fa", "auto"))

    def test_cli_xdna_reenables_preset_disabled_backend(self) -> None:
        preset = dict(self.coh.PRESETS["inkling"])
        preset["xdna"] = False
        parser = self.coh.build_parser()
        self.assertFalse(self.coh.resolve_serve_tuning(
            parser.parse_args(["serve", "--preset", "inkling"]), preset
        )["xdna"])
        self.assertTrue(self.coh.resolve_serve_tuning(
            parser.parse_args(["serve", "--preset", "inkling", "--xdna"]), preset
        )["xdna"])

    def test_invalid_tuning_is_rejected(self) -> None:
        parser = self.coh.build_parser()
        for argv in (
            ["serve", "--preset", "inkling", "--threads", "0"],
            ["serve", "--preset", "inkling", "--threads-batch=-1"],
            ["serve", "--preset", "inkling", "--cpu-mask", "xyz"],
            ["serve", "--preset", "inkling", "--cpu-range", "nope"],
            ["serve", "--preset", "inkling", "--ubatch", "0"],
            ["serve", "--preset", "inkling", "--batch", "0"],
        ):
            with self.subTest(argv=argv):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.resolve_serve_tuning(parser.parse_args(argv),
                                                  self.coh.PRESETS["inkling"])
        bad_preset = dict(self.coh.PRESETS["inkling"])
        bad_preset["flash_attn"] = "maybe"
        with self.assertRaises(self.coh.CohercerError):
            self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling"]), bad_preset
            )

    def test_user_affinity_drops_auto_pair_and_sizes_threads_to_popcount(self) -> None:
        parser = self.coh.build_parser()
        with mock.patch.object(
            self.coh,
            "derive_physical_core_affinity",
            return_value=(8, {"mask": "0xff", "strict": 1}),
        ):
            # Finding 1 + 2: --cpu-range drops auto mask/strict and sets -t to range count.
            t_range = self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling", "--cpu-range", "8-15"]),
                self.coh.PRESETS["inkling"],
            )
            self.assertEqual(t_range["threads"], 8)
            self.assertEqual(t_range["cpu_affinity"], {"range": "8-15"})

            # Finding 2: --cpu-mask 0xf drops auto 0xff/strict=1 and sets -t 4.
            t_mask = self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling", "--cpu-mask", "0xf"]),
                self.coh.PRESETS["inkling"],
            )
            self.assertEqual(t_mask["threads"], 4)
            self.assertEqual(t_mask["cpu_affinity"], {"mask": "0xf"})

            # --cpu-strict 0 alone drops auto pair (no mask, threads=None).
            t_strict = self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling", "--cpu-strict", "0"]),
                self.coh.PRESETS["inkling"],
            )
            self.assertIsNone(t_strict["threads"])
            self.assertEqual(t_strict["cpu_affinity"], {"strict": 0})

            # Batch affinity key drops auto pair and sizes -tb to batch mask popcount.
            t_batch = self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling", "--cpu-mask-batch", "0xf"]),
                self.coh.PRESETS["inkling"],
            )
            self.assertIsNone(t_batch["threads"])
            self.assertEqual(t_batch["threads_batch"], 4)
            self.assertEqual(t_batch["cpu_affinity"], {"batch_mask": "0xf"})

            # Finding 3: --threads 4 drops auto affinity completely.
            t_threads = self.coh.resolve_serve_tuning(
                parser.parse_args(["serve", "--preset", "inkling", "--threads", "4"]),
                self.coh.PRESETS["inkling"],
            )
            self.assertEqual(t_threads["threads"], 4)
            self.assertEqual(t_threads["cpu_affinity"], {})

    def test_rejects_uppercase_0x_and_invalid_ranges_and_strict(self) -> None:
        parser = self.coh.build_parser()
        for argv in (
            ["serve", "--preset", "inkling", "--cpu-mask", "0XFF"],
            ["serve", "--preset", "inkling", "--cpu-mask-batch", "0X0F"],
            ["serve", "--preset", "inkling", "--cpu-range", "5-2"],
            ["serve", "--preset", "inkling", "--cpu-range-batch", "5-2"],
            ["serve", "--preset", "inkling", "--cpu-range", "0-512"],
            ["serve", "--preset", "inkling", "--cpu-range-batch", "512-515"],
        ):
            with self.subTest(argv=argv):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh.resolve_serve_tuning(
                        parser.parse_args(argv), self.coh.PRESETS["inkling"]
                    )
        for bad_strict in (
            {"strict": 2},
            {"batch_strict": 2},
            {"strict": True},
            {"batch_strict": False},
        ):
            with self.subTest(bad_strict=bad_strict):
                with self.assertRaises(self.coh.CohercerError):
                    self.coh._coerce_cpu_affinity(bad_strict)

    def test_qwen_dry_run_json_has_no_inkling_keys(self) -> None:
        for preset_key in ("27b", "9b", "9b-npu"):
            with self.subTest(preset=preset_key):
                rc, plan, err = self._dry_run([], preset_key=preset_key)
                self.assertEqual(rc, 0, err)
                self.assertNotIn("xdna", plan)
                self.assertNotIn("tuning", plan)


class BackendDisabledTests(InklingTuningBase):
    def test_build_without_xdna_omits_env_but_keeps_vulkan_device(self) -> None:
        tuning = dict(self.coh.resolve_serve_tuning(
            self.coh.build_parser().parse_args(["serve", "--preset", "inkling", "--no-xdna"]),
            self.coh.PRESETS["inkling"],
        ))
        plan = self._build(self.coh.PRESETS["inkling"], tuning)
        self.assertFalse(tuning["xdna"])
        self.assertFalse(plan["xdna"])
        self.assertEqual(plan["env"], {})
        self.assertTrue(_has_pair(plan["argv"], "-dev", "Vulkan0"))

    def test_dry_run_disabled_drops_and_reports_inherited_env(self) -> None:
        with mock.patch.dict(os.environ, {
            "GGML_BACKEND_PATH": "/inherited/libggml-xdna.so",
            "GGML_XDNA_MODE": "accel",
        }):
            rc, plan, err = self._dry_run(["--no-xdna"])
        self.assertEqual(rc, 0, err)
        self.assertFalse(plan["xdna"])
        self.assertEqual(plan["env"], {})
        self.assertNotIn("GGML_BACKEND_PATH", plan["env"])
        self.assertNotIn("GGML_XDNA_MODE", plan["env"])
        notices = plan.get("notices", [])
        self.assertTrue(any("/inherited/libggml-xdna.so" in n for n in notices), notices)
        self.assertTrue(any("GGML_XDNA_MODE" in n for n in notices), notices)

    def test_dry_run_enabled_reports_overridden_inherited_path(self) -> None:
        with mock.patch.dict(os.environ, {"GGML_BACKEND_PATH": "a.so:b.so"}):
            rc, plan, err = self._dry_run([])
        self.assertEqual(rc, 0, err)
        self.assertTrue(plan["xdna"])
        self.assertEqual(plan["env"]["GGML_BACKEND_PATH"], "/repo/libggml-xdna.so")
        self.assertTrue(
            any("overriding inherited GGML_BACKEND_PATH" in n for n in plan.get("notices", []))
        )

    def test_dry_run_text_says_backend_is_disabled(self) -> None:
        preset = dict(self.coh.PRESETS["inkling"])
        out = io.StringIO()
        with (
            mock.patch.object(
                self.coh, "resolve_model_and_preset",
                return_value=(Path("/models/fake.gguf"), preset),
            ),
            mock.patch.object(
                self.coh, "select_serve_toolchain",
                return_value=(Path("llama-server"), Path("/repo/libggml-xdna.so")),
            ),
            mock.patch.object(self.coh, "_resolve_serve_cpu_moe", return_value=(None, None)),
            mock.patch.object(
                self.coh, "read_mem_available_bytes", return_value=int(17.5 * 1024**3)
            ),
            mock.patch.object(self.coh, "probe_systemd_run", return_value=True),
            contextlib.redirect_stdout(out),
        ):
            rc = self.coh.main(["serve", "--preset", "inkling", "--no-xdna", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("ggml-xdna=disabled", out.getvalue())


class PreflightModelTests(InklingTuningBase):
    def test_preflight_no_xdna_models_disabled_backend(self) -> None:
        rc, report, captured = self._preflight(["--no-xdna"])
        self.assertEqual(rc, 0)
        self.assertFalse(captured["xdna"])
        self.assertEqual(captured["ubatch"], 512)
        self.assertTrue(any("not modeled" in n for n in report["notes"]), report)

    def test_preset_xdna_and_ubatch_flow_into_preflight(self) -> None:
        rc, report, captured = self._preflight(
            [], preset_overrides={"xdna": False, "ubatch": 384}
        )
        self.assertEqual(rc, 0)
        self.assertFalse(captured["xdna"])
        self.assertEqual(captured["ubatch"], 384)
        self.assertTrue(any("not modeled" in n for n in report["notes"]), report)

    def test_cli_ubatch_overrides_preset_for_preflight(self) -> None:
        rc, _, captured = self._preflight(["--ubatch", "128"], preset_overrides={"ubatch": 384})
        self.assertEqual(rc, 0)
        self.assertEqual(captured["ubatch"], 128)


class DoctorBackendTests(InklingTuningBase):
    def test_doctor_reports_disabled_backend_and_prints_it(self) -> None:
        fake_xrt = {
            "xrt_smi_path": None, "available": False, "xrt_version": None,
            "amdxdna_version": None, "npu_fw_version": None, "bdf": None,
            "device_name": None, "power_mode": None,
        }
        with mock.patch.object(self.coh, "_probe_xrt_smi", return_value=fake_xrt):
            report = self.coh.collect_doctor_report(load_xdna=False)
        self.assertFalse(report["backend"]["xdna_enabled"])
        self.assertEqual(report["backend"]["disabled_reason"], "--no-xdna")

        buf = io.StringIO()
        with (
            mock.patch.object(self.coh, "collect_doctor_report", return_value=report),
            contextlib.redirect_stdout(buf),
        ):
            self.coh.cmd_doctor(argparse.Namespace(json=False, no_xdna=True))
        self.assertIn("libggml-xdna.so : disabled", buf.getvalue())

    def test_env_disable_is_reported(self) -> None:
        fake_xrt = {
            "xrt_smi_path": None, "available": False, "xrt_version": None,
            "amdxdna_version": None, "npu_fw_version": None, "bdf": None,
            "device_name": None, "power_mode": None,
        }
        with (
            mock.patch.dict(os.environ, {"GGML_XDNA_DISABLE": "1"}),
            mock.patch.object(self.coh, "_probe_xrt_smi", return_value=fake_xrt),
        ):
            report = self.coh.collect_doctor_report()
        self.assertFalse(report["backend"]["xdna_enabled"])
        self.assertEqual(report["backend"]["disabled_reason"], "GGML_XDNA_DISABLE=1")
        buf = io.StringIO()
        with (
            mock.patch.object(self.coh, "collect_doctor_report", return_value=report),
            contextlib.redirect_stdout(buf),
        ):
            self.coh.cmd_doctor(argparse.Namespace(json=False, no_xdna=False))
        out = buf.getvalue()
        self.assertIn("disabled (GGML_XDNA_DISABLE=1)", out)
        self.assertIn("plugin self-disables at load", out)


if __name__ == "__main__":
    unittest.main()
