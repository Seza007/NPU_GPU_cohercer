"""Contract tests for the ggml-xdna T1 profile compiler and hybrid eval harness.

Covers:
  * scripts/build_model_profile.py - --list-profiles JSON schema (`ggml-xdna/profile-list/v1`),
    synthetic GGUF v3 header discovery/ranking/incompatible-shape accounting,
    the `<dtype>_m<M>_n<N>_k<K>[_fm].{xclbin,insts.bin}` bundle naming contract that
    src/xdna-exec.cpp scans, and CLI validation (--dry-run, --top-k, --m-tiles).
  * scripts/run_hybrid_eval.py     - --dry-run matrix plan (`ggml-xdna/hybrid-eval/v1`),
    parse_npu_stats() on `ggml-xdna-stats-v1`, before-vs-after speedup math, GTT saved,
    thermal deltas, and format_markdown_report().

Stdlib only, no hardware, no NPU, no network. Every fixture lives in a
TemporaryDirectory so the whole suite stays well under the 250 MiB VmSize ceiling.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

PY_DIR = Path(__file__).resolve().parent
GGML_XDNA_ROOT = PY_DIR.parents[1]
SCRIPTS_DIR = GGML_XDNA_ROOT / "scripts"

PROFILE_SCRIPT = SCRIPTS_DIR / "build_model_profile.py"
EVAL_SCRIPT = SCRIPTS_DIR / "run_hybrid_eval.py"

SCHEMA_PROFILES = "ggml-xdna/profile-list/v1"
SCHEMA_PLAN = "ggml-xdna/profile-plan/v1"
SCHEMA_EVAL = "ggml-xdna/hybrid-eval/v1"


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


def _capture_json(module, argv: list[str]):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = module.main(argv)
    return rc, json.loads(buf.getvalue())


def _expect_system_exit(testcase: unittest.TestCase, module, argv: list[str]) -> None:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        with testcase.assertRaises(SystemExit):
            module.main(argv)


def _gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def build_gguf_v3(
    tensors: list[tuple[str, tuple[int, ...], int, int]],
    metadata: list[tuple[str, object]] | None = None,
) -> bytes:
    """Builds a minimal GGUF v3 header (magic + metadata + tensor infos)."""
    metadata = metadata or []
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, val in metadata:
        out += _gguf_str(key)
        if isinstance(val, str):
            out += struct.pack("<I", 8) + _gguf_str(val)
        elif isinstance(val, bool):
            out += struct.pack("<I", 7) + struct.pack("<?", val)
        elif isinstance(val, int):
            out += struct.pack("<I", 4) + struct.pack("<I", val & 0xFFFFFFFF)
        else:  # pragma: no cover - defensive
            raise TypeError(f"unsupported metadata value {val!r}")
    for name, dims, type_id, offset in tensors:
        out += _gguf_str(name)
        out += struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", type_id, offset)
    return bytes(out)


class ProfileCompilerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bp = _load_module("build_model_profile", PROFILE_SCRIPT)

    # -- --list-profiles ----------------------------------------------------
    def test_list_profiles_schema_and_builtins(self) -> None:
        rc, payload = _capture_json(self.bp, ["--list-profiles"])
        self.assertEqual(rc, 0)
        self.assertEqual(payload["schema"], SCHEMA_PROFILES)
        self.assertEqual(
            payload["supported_dtypes"], ["q4k", "q5k", "q6k", "bf16", "f16"]
        )
        self.assertIn(256, payload["allowed_m_tiles"])
        self.assertIn("cache_root", payload)

        names = {p["name"] for p in payload["profiles"]}
        self.assertLessEqual(
            {"qwen25-1.5b", "qwen35-9b", "qwen38-27b", "inkling2-mini"}, names
        )
        for prof in payload["profiles"]:
            self.assertIsInstance(prof["shapes"], list)
            self.assertGreaterEqual(prof["shape_count"], 1)
            self.assertIsInstance(prof["default_m_tiles"], list)
            for shape in prof["shapes"]:
                self.assertIn(shape["dtype"], self.bp.SUPPORTED_T1_DTYPES)
                self.assertGreater(shape["N"], 0)
                self.assertGreater(shape["K"], 0)

    # -- GGUF v3 discovery/ranking -----------------------------------------
    def test_discover_gguf_shapes_ranking_and_incompatible(self) -> None:
        tensors = [
            # 3 x q4k 256x256 (K=256, N=256) -> compatible, top FLOPs weight
            ("blk.0.attn_q.weight", (256, 256), 12, 0),
            ("blk.1.attn_q.weight", (256, 256), 12, 0),
            ("blk.2.attn_q.weight", (256, 256), 12, 0),
            # 2 x q5k 256x256 -> compatible
            ("blk.0.attn_k.weight", (256, 256), 13, 0),
            ("blk.1.attn_k.weight", (256, 256), 13, 0),
            # q6k uses n_core=16 (N divisible by 128)
            ("blk.0.ffn_down.weight", (256, 128), 14, 0),
            # bf16 compatible
            ("blk.0.ffn_up.weight", (256, 256), 30, 0),
            # misaligned N (48) and K (4), plus unsupported f32
            ("blk.0.attn_small.weight", (256, 48), 12, 0),
            ("blk.0.attn_tiny_k.weight", (4, 256), 12, 0),
            ("blk.0.bad_f32.weight", (256, 256), 0, 0),
        ]
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_gguf_") as td:
            path = Path(td) / "synthetic.gguf"
            path.write_bytes(
                build_gguf_v3(
                    tensors,
                    metadata=[("general.architecture", "qwen2")],
                )
            )
            info = self.bp.discover_gguf_shapes(path)

        self.assertEqual(info["gguf_version"], 3)
        self.assertEqual(info["n_tensors"], len(tensors))
        self.assertEqual(info["metadata"].get("general.architecture"), "qwen2")

        compatible = info["compatible_shapes"]
        self.assertEqual([s.dtype for s in compatible], ["q4k", "q5k", "bf16", "q6k"])
        self.assertEqual([s.count for s in compatible], [3, 2, 1, 1])
        # Ranked by descending FLOPs weight (count * N * K).
        weights = [s.flops_weight for s in compatible]
        self.assertEqual(weights, sorted(weights, reverse=True))
        self.assertEqual(weights[0], 3 * 256 * 256)
        for shape in compatible:
            self.assertEqual(shape.K % 256, 0)
            if shape.dtype == "q6k":
                self.assertEqual(shape.n_core, 16)
                self.assertEqual(shape.N % 128, 0)
            else:
                self.assertEqual(shape.n_core, 32)
                self.assertEqual(shape.N % 256, 0)

        bad = {(d["dtype"], d["N"], d["K"]): d for d in info["incompatible_shapes"]}
        self.assertIn(("q4k", 48, 256), bad)
        self.assertIn(("q4k", 256, 4), bad)
        self.assertIn(("f32", 256, 256), bad)
        self.assertIn("not divisible", bad[("q4k", 48, 256)]["reason"])
        self.assertIn("not divisible", bad[("q4k", 256, 4)]["reason"])
        self.assertIn("not in", bad[("f32", 256, 256)]["reason"])
        for rec in info["incompatible_shapes"]:
            self.assertGreater(rec["flops_weight"], 0)
            self.assertTrue(rec["example_tensor"].startswith("blk."))

        self.assertGreater(info["flops_coverage_ratio"], 0.0)
        self.assertLess(info["flops_coverage_ratio"], 1.0)
        # f32 has the largest incompatible weight here, so it must lead.
        self.assertEqual(info["incompatible_shapes"][0]["dtype"], "f32")

    def test_discover_gguf_top_k(self) -> None:
        tensors = [
            ("blk.0.a.weight", (256, 256), 12, 0),
            ("blk.1.a.weight", (256, 256), 13, 0),
            ("blk.2.a.weight", (256, 128), 14, 0),
        ]
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_gguf_") as td:
            path = Path(td) / "topk.gguf"
            path.write_bytes(build_gguf_v3(tensors))
            info = self.bp.discover_gguf_shapes(path, top_k=2)
        self.assertEqual(len(info["compatible_shapes"]), 2)
        self.assertEqual(len(info["dropped_by_top_k"]), 1)

    def test_discover_gguf_rejects_bad_header(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_gguf_") as td:
            path = Path(td) / "bad.gguf"
            path.write_bytes(b"NOPE" + b"\x00" * 24)
            with self.assertRaises(self.bp.GgufParseError):
                self.bp.discover_gguf_shapes(path)

    # -- Bundle naming contract (src/xdna-exec.cpp t1_scan_bundles) ---------
    def test_bundle_stem_contract(self) -> None:
        stem = self.bp.format_bundle_stem
        self.assertEqual(stem("q4k", 256, 8192, 4096, True), "q4k_m256_n8192_k4096_fm")
        self.assertEqual(stem("q4k", 256, 8192, 4096, False), "q4k_m256_n8192_k4096")
        self.assertEqual(stem("bf16", 512, 14336, 4096, True), "bf16_m512_n14336_k4096_fm")
        self.assertEqual(stem("f16", 256, 256, 256, True), "f16_m256_n256_k256_fm")
        # q6k/q5k are not fast-math capable: no _fm suffix even when requested.
        self.assertEqual(stem("q6k", 256, 8192, 4096, True), "q6k_m256_n8192_k4096")
        self.assertEqual(stem("q5k", 256, 8192, 4096, True), "q5k_m256_n8192_k4096")

        pattern = re.compile(
            r"^(q4k|q5k|q6k|bf16|f16)_m(32|64|128|256|512|1024)_n\d+_k\d+(_fm)?$"
        )
        for dtype in self.bp.SUPPORTED_T1_DTYPES:
            for fm in (False, True):
                name = stem(dtype, 256, 1024, 512, fm)
                self.assertRegex(name, pattern)
                self.assertEqual(
                    name.endswith("_fm"), bool(fm and dtype in self.bp.FAST_MATH_CAPABLE_DTYPES)
                )

    def test_fast_math_resolution(self) -> None:
        self.assertTrue(self.bp.resolve_fast_math("q4k", "auto"))
        self.assertTrue(self.bp.resolve_fast_math("bf16", "auto"))
        self.assertFalse(self.bp.resolve_fast_math("q6k", "auto"))
        self.assertFalse(self.bp.resolve_fast_math("q5k", "auto"))
        self.assertFalse(self.bp.resolve_fast_math("q4k", "exact"))
        self.assertFalse(self.bp.resolve_fast_math("q6k", "fast"))  # not FM-capable
        self.assertFalse(self.bp.resolve_fast_math("q5k", "fast"))
        self.assertTrue(self.bp.resolve_fast_math("q4k", "fast"))

    def test_plan_bundle_names_match_runtime_scan(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_plan_") as td:
            rc, plan = _capture_json(
                self.bp,
                [
                    "--profile", "qwen35-9b",
                    "--m-tiles", "256",
                    "--dry-run",
                    "--out-dir", td,
                ],
            )
        self.assertEqual(rc, 0)
        self.assertEqual(plan["schema"], SCHEMA_PLAN)
        self.assertTrue(plan["dry_run"])
        self.assertEqual(plan["m_tiles"], [256])
        self.assertGreaterEqual(len(plan["bundles"]), 1)

        for item in plan["bundles"]:
            self.assertTrue(item["xclbin_path"].endswith(".xclbin"))
            self.assertTrue(item["insts_path"].endswith(".insts.bin"))
            expected = (
                f"{item['dtype']}_m{item['m_tile']}_n{item['N']}_k{item['K']}"
                + ("_fm" if item["fast_math"] and item["dtype"] in ("q4k", "bf16", "f16") else "")
            )
            self.assertEqual(item["stem"], expected)
            if item["dtype"] == "q4k":
                self.assertTrue(item["stem"].endswith("_fm"))
            else:
                self.assertFalse(item["stem"].endswith("_fm"))

    def test_exact_flag_omits_fm_suffix(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_plan_") as td:
            rc, plan = _capture_json(
                self.bp,
                ["--profile", "qwen35-9b", "--m-tiles", "256", "--exact", "--dry-run", "--out-dir", td],
            )
        self.assertEqual(rc, 0)
        for item in plan["bundles"]:
            self.assertFalse(item["fast_math"])
            self.assertFalse(item["stem"].endswith("_fm"))

    # -- CLI validation ------------------------------------------------------
    def test_top_k_limits_shapes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_plan_") as td:
            rc, plan = _capture_json(
                self.bp,
                ["--profile", "qwen38-27b", "--m-tiles", "256", "--top-k", "2", "--dry-run", "--out-dir", td],
            )
        self.assertEqual(rc, 0)
        self.assertEqual(len(plan["bundles"]), 2)
        self.assertEqual(plan["summary"]["unique_shapes"], 2)

    def test_m_tiles_multi_and_uncompilable(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_plan_") as td:
            rc, plan = _capture_json(
                self.bp,
                ["--profile", "qwen25-1.5b", "--m-tiles", "128,256", "--dry-run", "--out-dir", td],
            )
        self.assertEqual(rc, 0)
        self.assertEqual(plan["m_tiles"], [128, 256])
        unique = plan["summary"]["unique_shapes"]
        self.assertEqual(plan["summary"]["total_bundles"], 2 * unique)

        # M_tile=64 passes argparse but IRON cannot compile it (m_macro < 128).
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_plan_") as td:
            rc, plan = _capture_json(
                self.bp,
                ["--profile", "qwen25-1.5b", "--m-tiles", "64", "--dry-run", "--out-dir", td],
            )
        self.assertEqual(rc, 0)
        self.assertEqual(plan["summary"]["total_bundles"], 0)
        self.assertTrue(plan["warnings"])

    def test_invalid_cli_rejected(self) -> None:
        _expect_system_exit(self, self.bp, [])
        _expect_system_exit(self, self.bp, ["--profile", "does-not-exist", "--dry-run"])
        _expect_system_exit(self, self.bp, ["--profile", "qwen25-1.5b", "--dry-run", "--top-k", "0"])
        _expect_system_exit(self, self.bp, ["--profile", "qwen25-1.5b", "--dry-run", "--m-tiles", "1000"])
        _expect_system_exit(self, self.bp, ["--profile", "qwen25-1.5b", "--dry-run", "--m-tiles", ""])
        _expect_system_exit(self, self.bp, ["--profile", "qwen25-1.5b", "--dry-run", "--cols", "6"])


class HybridEvalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.he = _load_module("run_hybrid_eval", EVAL_SCRIPT)

    # -- --dry-run plan ------------------------------------------------------
    def test_dry_run_plan_rows_and_env(self) -> None:
        rc, report = _capture_json(self.he, ["--dry-run", "--check-kv"])
        self.assertEqual(rc, 0)
        self.assertEqual(report["schema"], SCHEMA_EVAL)
        self.assertTrue(report["dry_run"])
        self.assertIn("build_stamp", report)
        self.assertIn("memory_probe", report)

        ids = [row["id"] for row in report["bench_plan"]]
        self.assertEqual(
            ids,
            [
                "before_stock_default",
                "before_stock_no_host",
                "after_plugin_inert",
                "after_hybrid_npu_igpu",
            ],
        )

        no_host = next(r for r in report["bench_plan"] if r["id"] == "before_stock_no_host")
        self.assertIn("--no-host", no_host["argv"])
        self.assertEqual(no_host["env"], {})

        inert = next(r for r in report["bench_plan"] if r["id"] == "after_plugin_inert")
        self.assertIn("GGML_BACKEND_PATH", inert["env"])
        self.assertNotIn("GGML_XDNA_MODE", inert["env"])

        hybrid = next(r for r in report["bench_plan"] if r["id"] == "after_hybrid_npu_igpu")
        env = hybrid["env"]
        self.assertEqual(env["GGML_XDNA_MODE"], "accel")
        self.assertEqual(env["GGML_XDNA_PROFILE"], "auto")
        self.assertEqual(env["GGML_XDNA_STATS"], "1")
        self.assertIn("GGML_XDNA_STATS_OUT", env)
        self.assertIn("GGML_BACKEND_PATH", env)

        # No row may pin host memory: the whole point is to measure UMA/GTT savings.
        for row in report["bench_plan"]:
            self.assertNotIn("--mlock", row["argv"])
        self.assertNotIn("--mlock", report["config"].get("llama_bench", ""))

        kv_ids = [row["id"] for row in report["kv_plan"]]
        self.assertEqual(kv_ids, ["stock_kv", "hybrid_kv"])
        for row in report["kv_plan"]:
            self.assertEqual(row["expected_code_word"], "ORBIT-742")
            self.assertEqual(len(row["prompts"]), 2)
        hybrid_kv = next(r for r in report["kv_plan"] if r["id"] == "hybrid_kv")
        self.assertEqual(hybrid_kv["env"]["GGML_XDNA_MODE"], "accel")
        self.assertEqual(hybrid_kv["env"]["GGML_XDNA_STATS"], "1")

    # -- parse_npu_stats -----------------------------------------------------
    def _stats_payload(self) -> dict:
        return {
            "schema": "ggml-xdna-stats-v1",
            "profile": "qwen25-1.5b",
            "fast_math": True,
            "accel_mode": True,
            "npu_t1_dispatches": 40,
            "npu_t1_slices": 120,
            "npu_t1_flops": 2_000_000_000_000,
            "npu_t1_us": 1_000_000,
            "npu_t1_kernel_us": 500_000,
            "cpu_fallbacks_no_bundle": 7,
            "cpu_fallbacks_other": 2,
            "hw_faults": 0,
            "per_shape": {
                "q4k_n256_k256": {
                    "dispatches": 20,
                    "slices": 60,
                    "flops": 1_000_000_000_000,
                    "us": 500_000,
                }
            },
        }

    def _write_stats(self, td: str, payload: dict) -> Path:
        path = Path(td) / "stats.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_parse_npu_stats_dispatched_ok_despite_cpu_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_stats_") as td:
            path = self._write_stats(td, self._stats_payload())
            stats = self.he.parse_npu_stats(path)

        self.assertTrue(stats["present"])
        self.assertEqual(stats["schema"], "ggml-xdna-stats-v1")
        self.assertEqual(stats["npu_t1_dispatches"], 40)
        # flops / (us * 1e6)
        self.assertEqual(stats["effective_wall_tflops"], 2.0)
        self.assertEqual(stats["effective_kernel_tflops"], 4.0)
        self.assertEqual(stats["effective_wall_tflops"], round(2e12 / (1_000_000 * 1e6), 4))
        self.assertEqual(stats["per_shape"]["q4k_n256_k256"]["effective_wall_tflops"], 2.0)

        # Slot A invariant: NPU dispatch success is independent of
        # cpu_fallbacks_no_bundle (small N shapes legitimately fall back to CPU).
        self.assertEqual(stats["cpu_fallbacks_no_bundle"], 7)
        self.assertEqual(stats["hw_faults"], 0)
        self.assertTrue(stats["npu_dispatched_ok"])

    def test_parse_npu_stats_failures(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ggml_xdna_stats_") as td:
            faulty = self._stats_payload()
            faulty["hw_faults"] = 3
            stats = self.he.parse_npu_stats(self._write_stats(td, faulty))
            self.assertFalse(stats["npu_dispatched_ok"])
            self.assertEqual(stats["hw_faults"], 3)

            zero = self._stats_payload()
            zero["npu_t1_dispatches"] = 0
            stats = self.he.parse_npu_stats(self._write_stats(td, zero))
            self.assertFalse(stats["npu_dispatched_ok"])

            missing = self.he.parse_npu_stats(Path(td) / "absent.json")
            self.assertFalse(missing["present"])
            self.assertFalse(missing["npu_dispatched_ok"])
            self.assertIn("not produced", missing["error"])

            bad = Path(td) / "bad.json"
            bad.write_text("{not json", encoding="utf-8")
            stats = self.he.parse_npu_stats(bad)
            self.assertFalse(stats["present"])
            self.assertFalse(stats["npu_dispatched_ok"])

    # -- comparison math -----------------------------------------------------
    def test_before_after_speedup_math(self) -> None:
        base = [
            {"shape": "pp512", "n_prompt": 512, "n_gen": 0, "avg_ts": 100.0, "stddev_ts": 1.0},
            {"shape": "tg64", "n_prompt": 0, "n_gen": 64, "avg_ts": 20.0, "stddev_ts": 0.5},
        ]
        after = [
            {"shape": "pp512", "n_prompt": 512, "n_gen": 0, "avg_ts": 150.0, "stddev_ts": 1.5},
            {"shape": "tg64", "n_prompt": 0, "n_gen": 64, "avg_ts": 18.0, "stddev_ts": 0.4},
        ]
        pairs = {p["shape"]: p for p in self.he._compare_bench_pair(base, after)}
        self.assertEqual(pairs["pp512"]["phase"], "prefill")
        self.assertEqual(pairs["pp512"]["speedup_x"], 1.5)
        self.assertEqual(pairs["pp512"]["delta_pct"], 50.0)
        self.assertEqual(pairs["tg64"]["phase"], "decode")
        self.assertEqual(pairs["tg64"]["speedup_x"], 0.9)
        self.assertEqual(pairs["tg64"]["delta_pct"], -10.0)

    def test_gtt_saved_calculation(self) -> None:
        gib = 1024 ** 3

        def mem(delta_bytes: int) -> dict:
            return {
                "gtt_used": {"before": 0, "peak": delta_bytes, "after": 0, "delta": delta_bytes},
                "meminfo": {},
            }

        bench = {
            "before_stock_default": {"status": "ok", "rows": [], "memory": mem(2 * gib)},
            "after_hybrid_npu_igpu": {"status": "ok", "rows": [], "memory": mem(gib // 2)},
        }
        comparison, _gates = self.he.compute_comparison_and_gates(bench, {})
        saved = comparison["gtt_saved_vs_stock_default"]
        self.assertIsNotNone(saved)
        self.assertEqual(saved["saved_bytes"], 2 * gib - gib // 2)
        self.assertEqual(saved["saved_mib"], 1536.0)
        self.assertEqual(saved["saved_pct"], 75.0)
        self.assertEqual(saved["stock_default_delta_mib"], 2048.0)
        self.assertEqual(saved["hybrid_delta_mib"], 512.0)

    def test_thermal_delta(self) -> None:
        before = {
            "cpu_tctl_c": 60.5,
            "igpu_edge_c": 50.0,
            "igpu_ppt_w": 10.0,
            "nvme_composite_c": 40.0,
        }
        after = {
            "cpu_tctl_c": 61.25,
            "igpu_edge_c": 52.5,
            "igpu_ppt_w": None,
            "nvme_composite_c": 39.9,
        }
        delta = self.he.compute_thermal_delta(before, after)
        self.assertEqual(delta["cpu_tctl_c"], 0.75)
        self.assertEqual(delta["igpu_edge_c"], 2.5)
        self.assertIsNone(delta["igpu_ppt_w"])
        self.assertEqual(delta["nvme_composite_c"], -0.1)

    # -- markdown rendering --------------------------------------------------
    def test_format_markdown_report(self) -> None:
        def bench_row(avg_ts: float) -> dict:
            return {
                "backends": "Vulkan,CPU",
                "shape": "pp512",
                "avg_ts": avg_ts,
                "stddev_ts": 1.0,
                "avg_ns": 11_111_111,
            }

        hybrid_stats = {
            "present": True,
            "profile": "qwen25-1.5b",
            "fast_math": True,
            "accel_mode": True,
            "npu_t1_dispatches": 40,
            "npu_t1_slices": 120,
            "npu_t1_flops": 2_000_000_000_000,
            "npu_t1_us": 1_000_000,
            "npu_t1_kernel_us": 500_000,
            "effective_wall_tflops": 2.0,
            "effective_kernel_tflops": 4.0,
            "cpu_fallbacks_no_bundle": 7,
            "cpu_fallbacks_other": 0,
            "hw_faults": 0,
            "npu_dispatched_ok": True,
            "per_shape": {
                "q4k_n256_k256": {
                    "dispatches": 20,
                    "slices": 60,
                    "flops": 1_000_000_000_000,
                    "us": 500_000,
                    "effective_wall_tflops": 2.0,
                }
            },
        }
        report = {
            "schema": SCHEMA_EVAL,
            "ok": False,
            "dry_run": False,
            "config": {
                "profile": "qwen25-1.5b",
                "model": "/models/qwen.gguf",
                "ngl": 14,
                "batch": 2048,
                "ubatch": 512,
                "reps": 3,
                "fast_math": True,
            },
            "build_stamp": {
                "llama_cpp": {
                    "build": "b1-ece963f",
                    "full_sha": "ece963f" + "0" * 33,
                    "dirty": False,
                },
                "plugin": {
                    "abi": "ggml-backend-v2",
                    "path": "/repo/build/libggml-xdna.so",
                    "size_bytes": 123456,
                    "sha256": "abcdef0123456789" + "0" * 48,
                    "mtime_utc": "2026-01-01T00:00:00+00:00",
                },
                "npu": {
                    "npu_device_name": "XDNA0",
                    "bdf": "0000:05:00.1",
                    "xrt_version": "2.19",
                    "amdxdna_version": "0.8",
                    "npu_fw_version": "1.0",
                    "power_mode": "default",
                },
                "host": {
                    "cpu_model": "AMD Ryzen AI",
                    "kernel_release": "6.14.0",
                    "mem_total_gib": 30.0,
                    "vram_total_mib": 512.0,
                    "gtt_total_mib": 8192.0,
                },
            },
            "bench_results": {
                "before_stock_default": {"status": "ok", "rows": [bench_row(90.0)]},
                "after_hybrid_npu_igpu": {
                    "status": "ok",
                    "rows": [bench_row(135.0)],
                    "npu_stats": hybrid_stats,
                },
            },
            "comparison": {
                "tps_vs_stock_default": [
                    {
                        "shape": "pp512",
                        "phase": "prefill",
                        "before_avg_ts": 90.0,
                        "after_avg_ts": 135.0,
                        "speedup_x": 1.5,
                        "delta_pct": 50.0,
                    }
                ],
                "tps_vs_stock_no_host": [],
                "memory_summary": {
                    "before_stock_default": {
                        "gtt_used_before_mib": 100.0,
                        "gtt_used_peak_mib": 200.0,
                        "gtt_used_delta_mib": 150.0,
                        "xdna_host_unevictable_delta_mib": 0.0,
                        "uma_mem_available_drop_mib": 300.0,
                        "retained_zero_ok": True,
                    }
                },
                "gtt_saved_vs_stock_default": {"saved_mib": 512.0, "saved_pct": 60.0},
                "kv_coherence": {"turn1_exact_match": True, "turn2_exact_match": True},
            },
            "gates": {
                "G-DEV": {"ok": True},
                "NPU-DISPATCH": {"ok": True},
            },
            "kv_results": {
                "stock_kv": {
                    "status": "ok",
                    "kv_recall_ok": True,
                    "avg_prompt_tps": 1000.5,
                    "avg_generation_tps": 40.2,
                    "wall_sec": 2.5,
                    "turn2_response": "ORBIT-742",
                },
                "hybrid_kv": {
                    "status": "ok",
                    "kv_recall_ok": True,
                    "avg_prompt_tps": 1100.5,
                    "avg_generation_tps": 41.2,
                    "wall_sec": 2.4,
                    "turn2_response": "ORBIT-742",
                },
            },
            "thermals": {
                "before": {"cpu_tctl_c": 60.0, "igpu_edge_c": 50.0, "igpu_ppt_w": 10.0, "nvme_composite_c": 40.0},
                "after": {"cpu_tctl_c": 62.0, "igpu_edge_c": 51.5, "igpu_ppt_w": None, "nvme_composite_c": 40.4},
                "delta": {"cpu_tctl_c": 2.0, "igpu_edge_c": 1.5, "igpu_ppt_w": None, "nvme_composite_c": 0.4},
            },
        }

        md = self.he.format_markdown_report(report)
        self.assertIn("b1-ece963f", md)
        self.assertIn("## Build & Hardware Provenance", md)
        self.assertIn("## Before-vs-After Throughput (`llama-bench`)", md)
        self.assertIn("| Row | Status | Backends | Shape | Avg t/s |", md)
        self.assertIn("Speedup vs `before_stock_default`", md)
        self.assertIn("## Hardware Silicon Proof (`ggml-xdna-stats-v1`)", md)
        self.assertIn("`npu_dispatched_ok` | `True`", md)
        self.assertIn("## UMA / GTT / XDNA_Host Actual Memory", md)
        self.assertIn("GTT Saved vs `before_stock_default`", md)
        self.assertIn("## Multi-Turn KV-Cache Coherence & Thermals", md)
        self.assertIn("ORBIT-742", md)
        self.assertIn("### Thermal Snapshot", md)
        self.assertIn("## Gate Summary", md)
        self.assertIn("`G-DEV`", md)
        # Missing iGPU PPT delta must render as n/a, not crash.
        self.assertIn("n/a", md)


if __name__ == "__main__":
    unittest.main()
