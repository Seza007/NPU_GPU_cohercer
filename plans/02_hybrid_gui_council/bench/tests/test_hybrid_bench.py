"""Comprehensive unittest suite for Phase 1 hybrid benchmark runner and gates."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from bench.hybrid_gates import (
    GateVerdict,
    evaluate_g1a,
    evaluate_g1b,
    evaluate_g2_rocm,
    evaluate_g5_pilot,
    evaluate_g7_option2_trigger,
    render_hybrid_gate_report,
    select_winning_engine,
)
from bench.run_screenshot_bench import (
    OpenAIHTTPVisionClient,
    ScreenshotMetric,
    VisionClient,
    main as screenshot_main,
    parse_gtt_used_gib,
    parse_rapl_energy_uj,
    parse_smaps_rollup_pss_gib,
    read_gtt_used_gib,
    read_rapl_energy_uj,
    run_benchmark,
    summarize_run,
    verify_backend_from_stderr,
)


ROOT = Path(__file__).resolve().parents[2]


class _DummyHTTPResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body


class _FakeTelemetryClient:
    def __init__(self, responses: list[dict]) -> None:
        self._responses = responses
        self._index = 0

    def infer(self, screenshot: str, runtime: str, quant: str) -> dict:
        resp = self._responses[self._index % len(self._responses)]
        self._index += 1
        return resp


class ScreenshotBenchTests(unittest.TestCase):
    def test_mock_all_runtimes_20_screenshots(self) -> None:
        for runtime in ("llama_vulkan", "llama_rocm", "flm"):
            rows = run_benchmark(runtime, screenshots=20, mock=True)
            self.assertEqual(len(rows), 20)
            summary = summarize_run(rows)
            self.assertTrue(summary["all_backends_verified"])
            self.assertEqual(summary["passed_count"], 20)
            self.assertEqual(summary["total_count"], 20)
            self.assertEqual(summary["total_tdrs"], 0)
            self.assertAlmostEqual(summary["vit_share_pct"], 12.5)
            self.assertAlmostEqual(summary["vit_share_of_ttft_pct"], 25.0)

    def test_cli_mock_20_screenshots_writes_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "bench.run_screenshot_bench",
                    "--mock",
                    "--runtime",
                    "flm",
                    "--quant",
                    "Inkling-2-Mini-NPU2",
                    "--screenshots",
                    "20",
                    "--out",
                    str(out_file),
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["runtime"], "flm")
            self.assertEqual(len(payload["metrics"]), 20)
            summary = payload["summary"]
            for key in (
                "vit_ms",
                "vit_ms_p95",
                "ttft_ms",
                "ttft_ms_p95",
                "total_step_s",
                "total_step_s_p95",
                "vit_share_pct",
                "vit_share_of_ttft_pct",
                "decode_tok_s",
                "median_energy_j",
                "peak_pss_gib",
                "peak_swap_mib",
                "max_major_faults_per_s",
                "total_tdrs",
                "all_backends_verified",
                "passed_count",
                "total_count",
            ):
                self.assertIn(key, summary)

    def test_screenshot_metric_auto_rejects_unverified_and_tdr(self) -> None:
        unverified = ScreenshotMetric("s1", "llama_vulkan", "q", "1080p", backend_verified=False)
        self.assertFalse(unverified.passed)
        self.assertIn("backend unverified", unverified.failure_reason)

        tdr_row = ScreenshotMetric("s2", "llama_rocm", "q", "1080p", kernel_resets_tdrs=2)
        self.assertFalse(tdr_row.passed)
        self.assertIn("TDR", tdr_row.failure_reason)

        mutated = ScreenshotMetric("s3", "flm", "q", "1080p")
        self.assertTrue(mutated.passed)
        mutated.kernel_resets_tdrs = 1
        self.assertFalse(mutated.validate())
        self.assertFalse(mutated.passed)

    def test_run_benchmark_without_client_marks_unverified(self) -> None:
        rows = run_benchmark("llama_vulkan", screenshots=3, mock=False, client=None)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not r.passed and not r.backend_verified for r in rows))
        summary = summarize_run(rows)
        self.assertFalse(summary["all_backends_verified"])
        self.assertEqual(summary["passed_count"], 0)

    def test_run_benchmark_honors_client_telemetry_and_summarizes(self) -> None:
        client = _FakeTelemetryClient(
            [
                {
                    "vit_ms": 1000.0,
                    "prefill_ms": 1000.0,
                    "decode_tok_s": 12.0,
                    "action_tokens": 24,
                    "total_step_s": 4.0,
                    "pkg_energy_j": 20.0,
                    "pss_gib": 14.0,
                    "gtt_gib": 12.0,
                    "swap_mib": 10.0,
                    "major_faults_per_s": 0.5,
                    "temp_peak_c": 75.0,
                    "backend_verified": True,
                    "kernel_resets_tdrs": 0,
                },
                {
                    "vit_ms": 2000.0,
                    "prefill_ms": 1000.0,
                    "decode_tok_s": 10.0,
                    "action_tokens": 20,
                    "total_step_s": 5.0,
                    "pkg_energy_j": 30.0,
                    "pss_gib": 16.0,
                    "gtt_gib": 14.0,
                    "swap_mib": 64.0,
                    "major_faults_per_s": 1.5,
                    "temp_peak_c": 82.0,
                    "backend_verified": False,
                    "kernel_resets_tdrs": 1,
                },
            ]
        )
        self.assertIsInstance(client, VisionClient)
        rows = run_benchmark("llama_vulkan", screenshots=2, client=client)
        self.assertTrue(rows[0].passed)
        self.assertFalse(rows[1].passed)
        self.assertEqual(rows[1].kernel_resets_tdrs, 1)

        summary = summarize_run(rows)
        self.assertEqual(summary["passed_count"], 1)
        self.assertEqual(summary["total_count"], 2)
        self.assertFalse(summary["all_backends_verified"])
        self.assertEqual(summary["total_tdrs"], 1)
        self.assertAlmostEqual(summary["total_step_s"], 4.5)
        self.assertAlmostEqual(summary["total_step_s_p95"], 5.0)
        self.assertAlmostEqual(summary["vit_ms"], 1500.0)
        self.assertAlmostEqual(summary["ttft_ms"], 2500.0)
        self.assertAlmostEqual(summary["vit_share_pct"], 100.0 * 1500.0 / 4500.0)
        self.assertAlmostEqual(summary["vit_share_of_ttft_pct"], 60.0)
        self.assertAlmostEqual(summary["median_energy_j"], 25.0)
        self.assertAlmostEqual(summary["peak_pss_gib"], 16.0)
        self.assertAlmostEqual(summary["peak_swap_mib"], 64.0)
        self.assertAlmostEqual(summary["max_major_faults_per_s"], 1.5)

    def test_openai_http_vision_client_llama_and_flm_endpoints(self) -> None:
        seen: list[tuple[str, dict]] = []

        def fake_opener(req, timeout=120):
            seen.append((req.full_url, json.loads(req.data.decode("utf-8"))))
            return _DummyHTTPResponse(
                json.dumps(
                    {
                        "choices": [{"message": {"content": '{"action": "wait"}'}}],
                        "usage": {"completion_tokens": 12},
                        "timings": {"prompt_ms": 800.0, "predicted_per_second": 14.5},
                    }
                ).encode("utf-8")
            )

        llama_client = OpenAIHTTPVisionClient("http://127.0.0.1:8080/v1", opener=fake_opener)
        flm_client = OpenAIHTTPVisionClient("http://127.0.0.1:52625/v1", opener=fake_opener)

        r1 = llama_client.infer("screen1", "llama_vulkan", "UD-Q3_K_XL")
        r2 = flm_client.infer("screen2", "flm", "inkling-2:mini")

        self.assertEqual(seen[0][0], "http://127.0.0.1:8080/v1/chat/completions")
        self.assertEqual(seen[1][0], "http://127.0.0.1:52625/v1/chat/completions")
        self.assertEqual(seen[0][1]["max_tokens"], 60)
        self.assertEqual(r1["timings"]["prompt_ms"], 800.0)
        self.assertEqual(r2["usage"]["completion_tokens"], 12)

    def test_in_process_main_cli_mock(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "sub" / "res.json"
            rc = screenshot_main(
                ["--mock", "--runtime", "llama_rocm", "--screenshots", "5", "--out", str(out_path)]
            )
            self.assertEqual(rc, 0)
            data = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(data["summary"]["total_count"], 5)


class ParserTests(unittest.TestCase):
    def test_rapl_pss_and_gtt_parsers(self) -> None:
        self.assertAlmostEqual(parse_rapl_energy_uj("1230000\n"), 1.23)
        with self.assertRaises(ValueError):
            parse_rapl_energy_uj("-5")
        with self.assertRaises(ValueError):
            parse_rapl_energy_uj("")

        smaps = "Rss: 2097152 kB\nPss: 1048576 kB\nSwap: 0 kB\n"
        self.assertAlmostEqual(parse_smaps_rollup_pss_gib(smaps), 1.0)
        with self.assertRaises(ValueError):
            parse_smaps_rollup_pss_gib("Rss: 100 kB\n")

        # Sysfs integer bytes
        self.assertAlmostEqual(parse_gtt_used_gib(str(2 * 1024**3)), 2.0)
        # Debugfs amdgpu_gem_info format (GTT after and before)
        gem_info_a = "1073741824 bytes in 42 objects (GTT)\n"
        gem_info_b = "pid 1234:\n\tGTT: 3221225472 bytes in 80 objects\n"
        self.assertAlmostEqual(parse_gtt_used_gib(gem_info_a), 1.0)
        self.assertAlmostEqual(parse_gtt_used_gib(gem_info_b), 3.0)
        with self.assertRaises(ValueError):
            parse_gtt_used_gib("VRAM only 100 bytes")

    def test_readers_handle_files_and_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rapl = Path(tmp) / "energy_uj"
            rapl.write_text("5000000\n", encoding="utf-8")
            self.assertAlmostEqual(read_rapl_energy_uj(rapl), 5.0)

            gtt_sysfs = Path(tmp) / "mem_info_gtt_used"
            gtt_sysfs.write_text(str(4 * 1024**3), encoding="utf-8")
            self.assertAlmostEqual(read_gtt_used_gib(gtt_sysfs), 4.0)

            self.assertEqual(read_rapl_energy_uj(Path(tmp) / "missing"), 0.0)
            self.assertEqual(read_gtt_used_gib(Path(tmp) / "missing"), 0.0)

    def test_verify_backend_from_stderr(self) -> None:
        self.assertTrue(verify_backend_from_stderr("llama_vulkan", "ggml_vulkan: 0 = RADV KRACKAN1"))
        self.assertFalse(verify_backend_from_stderr("llama_vulkan", "ggml_vulkan: no Vulkan devices; falling back to CPU"))
        self.assertFalse(verify_backend_from_stderr("llama_vulkan", "using CPU backend"))
        self.assertFalse(verify_backend_from_stderr("llama_vulkan", ""))

        self.assertTrue(verify_backend_from_stderr("llama_rocm", "ggml_hip: found 1 ROCm devices (gfx1152)"))
        self.assertFalse(verify_backend_from_stderr("llama_rocm", "no HIP devices; using CPU backend"))

        self.assertTrue(verify_backend_from_stderr("flm", "FLM initialized /dev/accel/accel0 amdxdna aie2p"))
        self.assertFalse(verify_backend_from_stderr("flm", "failed to open /dev/accel/accel0; NPU unavailable"))

        with self.assertRaises(ValueError):
            verify_backend_from_stderr("unknown", "vulkan")


class HybridGateTests(unittest.TestCase):
    def _passing_summary(self, **overrides) -> dict:
        base = {
            "total_step_s": 4.5,
            "peak_pss_gib": 17.5,
            "max_major_faults_per_s": 5.0,
            "peak_swap_mib": 512.0,
            "total_tdrs": 0,
            "all_backends_verified": True,
        }
        base.update(overrides)
        return base

    def test_g1a_boundaries(self) -> None:
        self.assertTrue(evaluate_g1a(self._passing_summary()).passed)
        for bad in (
            {"total_step_s": 4.51},
            {"peak_pss_gib": 17.51},
            {"max_major_faults_per_s": 5.01},
            {"peak_swap_mib": 512.1},
            {"total_tdrs": 1},
            {"all_backends_verified": False},
        ):
            verdict = evaluate_g1a(self._passing_summary(**bad))
            self.assertFalse(verdict.passed, f"expected fail for {bad}")
            self.assertEqual(verdict.recommendation, "NO-GO")

    def test_g1b_boundaries_stretch_and_gpu_comparison(self) -> None:
        flm_ok = self._passing_summary(total_step_s=3.0)
        v = evaluate_g1b(flm_ok, egress_zero=True, synthetic_only=True, mem_available_gib=2.0)
        self.assertTrue(v.passed)
        self.assertEqual(v.recommendation, "ADOPT FLM")
        self.assertIn("3.0s", v.summary)

        # Fails when egress_zero, synthetic_only, or MemAvailable fails
        self.assertFalse(evaluate_g1b(flm_ok, egress_zero=False, synthetic_only=True).passed)
        self.assertFalse(evaluate_g1b(flm_ok, egress_zero=True, synthetic_only=False).passed)
        self.assertFalse(
            evaluate_g1b(flm_ok, egress_zero=True, synthetic_only=True, mem_available_gib=1.99).passed
        )

        # GPU comparison: faster healthy GPU rejects FLM adoption
        gpu_fast = self._passing_summary(total_step_s=2.8)
        flm_slower = self._passing_summary(total_step_s=4.0)
        v_keep_gpu = evaluate_g1b(
            flm_slower, gpu_fast, egress_zero=True, synthetic_only=True
        )
        self.assertFalse(v_keep_gpu.passed)
        self.assertEqual(v_keep_gpu.recommendation, "KEEP GPU")

        # Unhealthy GPU with TDR does not block FLM adoption
        gpu_tdr = self._passing_summary(total_step_s=2.8, total_tdrs=1)
        v_adopt = evaluate_g1b(
            flm_slower, gpu_tdr, egress_zero=True, synthetic_only=True
        )
        self.assertTrue(v_adopt.passed)
        self.assertEqual(v_adopt.recommendation, "ADOPT FLM")

    def test_g2_rocm_boundaries(self) -> None:
        # Exact 15% improvement + 0 TDRs passes
        self.assertTrue(
            evaluate_g2_rocm(
                {"total_step_s": 5.0},
                {"total_step_s": 4.25, "total_tdrs": 0},
            ).passed
        )
        # 14.9% improvement fails
        v_slow = evaluate_g2_rocm(
            {"total_step_s": 5.0},
            {"total_step_s": 4.255, "total_tdrs": 0},
        )
        self.assertFalse(v_slow.passed)
        self.assertEqual(v_slow.recommendation, "KEEP Vulkan")

        # TDR > 0 or unverified backend fails
        self.assertFalse(
            evaluate_g2_rocm(
                {"total_step_s": 5.0},
                {"total_step_s": 3.0, "total_tdrs": 1},
            ).passed
        )
        self.assertFalse(
            evaluate_g2_rocm(
                {"total_step_s": 5.0},
                {"total_step_s": 3.0, "total_tdrs": 0, "all_backends_verified": False},
            ).passed
        )

    def test_g5_pilot_boundaries(self) -> None:
        self.assertTrue(evaluate_g5_pilot(4, 5, 4.5, 6.5).passed)
        self.assertFalse(evaluate_g5_pilot(3, 5, 4.5, 6.5).passed)
        self.assertFalse(evaluate_g5_pilot(0, 0, 4.5, 6.5).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.51, 6.5).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.5, 6.51).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.0, 5.0, decode_tok_s=9.9).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.0, 5.0, peak_temp_c=88.1).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.0, 5.0, total_tdrs=1).passed)
        self.assertFalse(evaluate_g5_pilot(5, 5, 4.0, 5.0, browser_ooms=1).passed)
        self.assertFalse(
            evaluate_g5_pilot(5, 5, 4.0, 5.0, max_major_faults_per_s=1.0).passed
        )

    def test_g7_option2_trigger_all_four_conjunctive_conditions(self) -> None:
        base = dict(
            flm_adopted=False,
            gpu_g5_passed=False,
            vit_share_pct=45.0,
            vit_ms=3000.0,
            energy_reduction_pct=0.0,
            predicted_amdahl_saving_s=1.5,
        )
        self.assertTrue(evaluate_g7_option2_trigger(**base).passed)

        # Second ViT branch: >=40% share & >=1500ms & >=40% energy win
        energy_branch = dict(
            flm_adopted=False,
            gpu_g5_passed=False,
            vit_share_pct=40.0,
            vit_ms=1500.0,
            energy_reduction_pct=40.0,
            predicted_amdahl_saving_s=1.5,
        )
        self.assertTrue(evaluate_g7_option2_trigger(**energy_branch).passed)

        for override in (
            {"flm_adopted": True},
            {"gpu_g5_passed": True},
            {"vit_share_pct": 44.9},
            {"vit_ms": 2999.9},
            {"predicted_amdahl_saving_s": 1.49},
        ):
            self.assertFalse(
                evaluate_g7_option2_trigger(**(base | override)).passed,
                f"expected closed for {override}",
            )

        self.assertFalse(
            evaluate_g7_option2_trigger(**(energy_branch | {"energy_reduction_pct": 39.9})).passed
        )

    def test_select_winning_engine_and_playbooks(self) -> None:
        # Healthy Vulkan proceeds to Phase 2
        healthy = select_winning_engine(
            {"total_step_s": 4.0, "peak_pss_gib": 14.9, "decode_tok_s": 14.0}
        )
        self.assertEqual(healthy["engine"], "vulkan")
        self.assertEqual(healthy["recommendation"], "Proceed to Phase 2")

        # ROCm < 15% faster stays on Vulkan; >= 15% faster switches to ROCm
        stay_vk = select_winning_engine(
            {"total_step_s": 5.0},
            rocm={"total_step_s": 4.4, "total_tdrs": 0},
        )
        self.assertEqual(stay_vk["engine"], "vulkan")

        pick_rocm = select_winning_engine(
            {"total_step_s": 5.0},
            rocm={"total_step_s": 4.2, "total_tdrs": 0},
        )
        self.assertEqual(pick_rocm["engine"], "rocm")

        # FLM wins only if egress_zero and parity_ok are both True
        pick_flm = select_winning_engine(
            {"total_step_s": 4.2},
            flm={"total_step_s": 3.1, "total_tdrs": 0},
            flm_egress_zero=True,
            flm_parity_ok=True,
        )
        self.assertEqual(pick_flm["engine"], "flm")

        blocked_flm = select_winning_engine(
            {"total_step_s": 4.2},
            flm={"total_step_s": 2.5, "total_tdrs": 0},
            flm_egress_zero=False,
            flm_parity_ok=True,
        )
        self.assertEqual(blocked_flm["engine"], "vulkan")

        # Playbook F1: ViT dominates (> 4.5s step and high ViT share/ms)
        f1 = select_winning_engine(
            {"total_step_s": 5.5, "vit_share_pct": 50.0, "vit_ms": 2750.0, "peak_pss_gib": 15.0}
        )
        self.assertTrue(f1["recommendation"].startswith("Playbook F1"))

        # Playbook F2: decode/VRAM-bandwidth dominates
        f2 = select_winning_engine(
            {"total_step_s": 5.5, "vit_share_pct": 15.0, "vit_ms": 800.0, "decode_tok_s": 7.5, "peak_pss_gib": 15.0}
        )
        self.assertTrue(f2["recommendation"].startswith("Playbook F2"))

        # Playbook F3: PSS > 17.5 GiB or swap thrashing
        f3_pss = select_winning_engine({"total_step_s": 5.0, "peak_pss_gib": 18.0})
        self.assertTrue(f3_pss["recommendation"].startswith("Playbook F3"))

        f3_swap = select_winning_engine(
            {"total_step_s": 4.2, "peak_pss_gib": 16.0, "peak_swap_mib": 700.0, "max_major_faults_per_s": 8.0}
        )
        self.assertTrue(f3_swap["recommendation"].startswith("Playbook F3"))

    def test_render_hybrid_gate_report(self) -> None:
        table = render_hybrid_gate_report(
            [
                GateVerdict("G1A", True, "ok", "GO"),
                GateVerdict("G2", False, "too slow", "KEEP Vulkan"),
            ]
        )
        self.assertIn("| G1A | PASS | ok | GO |", table)
        self.assertIn("| G2 | FAIL | too slow | KEEP Vulkan |", table)


class LlamaBenchWrapperTests(unittest.TestCase):
    def test_bash_syntax_ok(self) -> None:
        proc = subprocess.run(
            ["bash", "-n", "bench/run_llama_bench.sh"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_engine_dispatch_dry_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "m.gguf"
            model.write_bytes(b"gguf")

            # CPU mode automatically injects -ngl 0 and uses LLAMA_BENCH_CPU_BIN
            env = dict(os.environ)
            env["LLAMA_BENCH_CPU_BIN"] = "/custom/cpu-bench"
            proc_cpu = subprocess.run(
                ["bash", "bench/run_llama_bench.sh", "-m", str(model), "--engine", "cpu", "--dry-run"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_cpu.returncode, 0, proc_cpu.stderr)
            self.assertIn("/custom/cpu-bench", proc_cpu.stdout)
            self.assertIn("-ngl 0", proc_cpu.stdout)

            # ROCm mode uses LLAMA_BENCH_ROCM_BIN and HSA_OVERRIDE_GFX_VERSION
            env["LLAMA_BENCH_ROCM_BIN"] = "/custom/rocm-bench"
            proc_rocm = subprocess.run(
                ["bash", "bench/run_llama_bench.sh", "-m", str(model), "--engine", "rocm", "--dry-run"],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_rocm.returncode, 0, proc_rocm.stderr)
            self.assertIn("/custom/rocm-bench", proc_rocm.stdout)
            self.assertIn("HSA_OVERRIDE_GFX_VERSION=", proc_rocm.stdout)

            # Unsupported engine fails cleanly with exit 2
            proc_bad = subprocess.run(
                ["bash", "bench/run_llama_bench.sh", "-m", str(model), "--engine", "bad-eng", "--dry-run"],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 2)

    def test_cpu_fallback_and_require_backend_proof_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model = tmp_path / "m.gguf"
            model.write_bytes(b"gguf")
            out_dir = tmp_path / "results"

            for msg in ("using CPU backend", "no Vulkan devices", "falling back to CPU"):
                stub = tmp_path / "stub_fallback.sh"
                stub.write_text(
                    "#!/usr/bin/env bash\n"
                    f"printf '%s\\n' '{msg}' >&2\n"
                    "printf '[{\"n_prompt\": 512, \"n_gen\": 0, \"avg_ts\": 20.0}]\\n'\n",
                    encoding="utf-8",
                )
                stub.chmod(0o755)
                env = dict(os.environ)
                env["LLAMA_BENCH_VULKAN_BIN"] = str(stub)
                proc = subprocess.run(
                    [
                        "bash", "bench/run_llama_bench.sh",
                        "-m", str(model),
                        "--engine", "vulkan",
                        "--no-sensors",
                        "--out-dir", str(out_dir),
                    ],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 2, f"expected exit 2 for {msg}: {proc.stderr}")

            # Minimal JSON without stderr fails when --require-backend-proof is passed
            minimal_stub = tmp_path / "stub_minimal.sh"
            minimal_stub.write_text(
                "#!/usr/bin/env bash\n"
                "printf '[{\"n_prompt\": 512, \"n_gen\": 0, \"avg_ts\": 500.0}]\\n'\n",
                encoding="utf-8",
            )
            minimal_stub.chmod(0o755)
            env = dict(os.environ)
            env["LLAMA_BENCH_VULKAN_BIN"] = str(minimal_stub)

            proc_no_flag = subprocess.run(
                [
                    "bash", "bench/run_llama_bench.sh",
                    "-m", str(model),
                    "--engine", "vulkan",
                    "--no-sensors",
                    "--out-dir", str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_no_flag.returncode, 0, proc_no_flag.stderr)

            proc_strict = subprocess.run(
                [
                    "bash", "bench/run_llama_bench.sh",
                    "-m", str(model),
                    "--engine", "vulkan",
                    "--require-backend-proof",
                    "--no-sensors",
                    "--out-dir", str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_strict.returncode, 2, proc_strict.stderr)

            # ROCm stub with HIP stderr passes
            rocm_stub = tmp_path / "stub_rocm.sh"
            rocm_stub.write_text(
                "#!/usr/bin/env bash\n"
                "printf 'ggml_hip: found 1 ROCm device\\n' >&2\n"
                "printf '[{\"n_prompt\": 512, \"n_gen\": 0, \"avg_ts\": 650.0}]\\n'\n",
                encoding="utf-8",
            )
            rocm_stub.chmod(0o755)
            env["LLAMA_BENCH_ROCM_BIN"] = str(rocm_stub)
            proc_rocm = subprocess.run(
                [
                    "bash", "bench/run_llama_bench.sh",
                    "-m", str(model),
                    "--engine", "rocm",
                    "--require-backend-proof",
                    "--no-sensors",
                    "--out-dir", str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc_rocm.returncode, 0, proc_rocm.stderr)


if __name__ == "__main__":
    unittest.main()
