"""Tests for Phase 0 hybrid checks, slice unit, and verification scripts."""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from setup import checks

GiB = 1024 ** 3
REPO = Path(__file__).resolve().parents[2]

MULTI_GPU_VULKANINFO = """\
==========
VULKANINFO
==========

Layers: count = 1
\tDevices: count = 2
\t\tGPU id = 0 (AMD Radeon 860M Graphics (RADV KRACKAN1))
\t\tGPU id = 1 (llvmpipe (LLVM 23.1.4, 256 bits))

GPU0:
VkPhysicalDeviceProperties:
---------------------------
\tapiVersion        = 1.4.354 (4211042)
\tdeviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName        = AMD Radeon 860M Graphics (RADV KRACKAN1)
\tmaxMemoryAllocationSize           = 0xfffffffc
\tdriverName                                           = radv
\tmaxBufferSize                                                                 = 0xfffffffc
memoryHeaps: count = 2
\tmemoryHeaps[0]:
\t\tsize   = 4251475968 (0xfd686000) (3.96 GiB)
\tmemoryHeaps[1]:
\t\tsize   = 19327352832 (0x480000000) (18.00 GiB)

GPU1:
VkPhysicalDeviceProperties:
---------------------------
\tapiVersion        = 1.4.354 (4211042)
\tdeviceType        = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName        = llvmpipe (LLVM 23.1.4, 256 bits)
\tmaxMemoryAllocationSize           = 0x80000000
\tdriverName                                           = llvmpipe
\tmaxBufferSize                                                                 = 0xffffffff
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 24435134464 (0x5b0729000) (22.76 GiB)
"""

LLVMPIPE_ONLY_VULKANINFO = """\
GPU0:
\tapiVersion        = 1.4.354 (4211042)
\tdeviceType        = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName        = llvmpipe (LLVM 23.1.4, 256 bits)
\tmaxMemoryAllocationSize           = 0x80000000
\tdriverName                                           = llvmpipe
\tmaxBufferSize                                                                 = 0xffffffff
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 24435134464 (0x5b0729000) (22.76 GiB)
"""

REVERSED_ORDER_VULKANINFO = """\
GPU0:
\tdeviceType        = PHYSICAL_DEVICE_TYPE_CPU
\tdeviceName        = llvmpipe (LLVM 23.1.4, 256 bits)
\tdriverName        = llvmpipe
\tmaxMemoryAllocationSize = 0x80000000
\tmaxBufferSize     = 0x80000000
GPU1:
\tapiVersion        = 1.4.354
\tdeviceType        = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU
\tdeviceName        = AMD Radeon 860M Graphics (RADV KRACKAN1)
\tdriverName        = radv
\tmaxMemoryAllocationSize = 0xfffffffc
\tmaxBufferSize     = 0xfffffffc
"""


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = checks.main(argv)
    return code, buf.getvalue()


class MultiGpuVulkanTests(unittest.TestCase):
    def test_parse_per_device_blocks(self) -> None:
        devices = checks.parse_vulkaninfo_by_device(MULTI_GPU_VULKANINFO)
        self.assertEqual(set(devices), {"GPU0", "GPU1"})
        self.assertEqual(
            devices["GPU0"]["deviceName"],
            "AMD Radeon 860M Graphics (RADV KRACKAN1)",
        )
        self.assertEqual(devices["GPU0"]["driverName"], "radv")
        self.assertEqual(devices["GPU0"]["deviceType"], "PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU")
        self.assertEqual(devices["GPU0"]["maxMemoryAllocationSize"], 0xFFFFFFFC)
        self.assertEqual(devices["GPU0"]["maxBufferSize"], 0xFFFFFFFC)
        self.assertEqual(devices["GPU0"]["heaps"], [4251475968, 19327352832])
        self.assertEqual(devices["GPU1"]["driverName"], "llvmpipe")
        self.assertEqual(devices["GPU1"]["maxMemoryAllocationSize"], 0x80000000)

    def test_check_gpu0_selects_radv_and_ignores_llvmpipe(self) -> None:
        verdict = checks.check_vulkan_gpu0(MULTI_GPU_VULKANINFO)
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["gpu_id"], "GPU0")
        self.assertEqual(
            verdict["device_name"],
            "AMD Radeon 860M Graphics (RADV KRACKAN1)",
        )
        self.assertTrue(verdict["llvmpipe_present"])
        self.assertAlmostEqual(verdict["max_alloc_gib"], 0xFFFFFFFC / GiB, places=5)
        self.assertAlmostEqual(verdict["max_buffer_gib"], 0xFFFFFFFC / GiB, places=5)
        self.assertIsNone(verdict["error"])

    def test_rejects_when_only_llvmpipe_present(self) -> None:
        verdict = checks.check_vulkan_gpu0(LLVMPIPE_ONLY_VULKANINFO)
        self.assertFalse(verdict["ok"])
        self.assertTrue(verdict["llvmpipe_present"])
        self.assertIsNone(verdict["device_name"])
        self.assertIn("llvmpipe", verdict["error"].lower())

    def test_selects_radv_even_if_llvmpipe_is_gpu0(self) -> None:
        verdict = checks.check_vulkan_gpu0(REVERSED_ORDER_VULKANINFO)
        self.assertTrue(verdict["ok"])
        self.assertEqual(verdict["gpu_id"], "GPU1")
        self.assertTrue(verdict["llvmpipe_present"])

    def test_rejects_empty_vulkaninfo(self) -> None:
        verdict = checks.check_vulkan_gpu0("VkResult = VK_SUCCESS\n")
        self.assertFalse(verdict["ok"])
        self.assertFalse(verdict["llvmpipe_present"])
        self.assertIn("no GPU", verdict["error"])

    def test_rejects_undersized_gpu0_alloc_cap(self) -> None:
        small = REVERSED_ORDER_VULKANINFO.replace("0xfffffffc", "0x80000000")
        verdict = checks.check_vulkan_gpu0(small)
        self.assertFalse(verdict["ok"])
        self.assertIn("maxMemoryAllocationSize", verdict["error"])


class SysfsGttTests(unittest.TestCase):
    def test_check_sysfs_gtt_thresholds(self) -> None:
        ok_res = checks.check_sysfs_gtt(18 * GiB, 2 * GiB, min_total_gib=14.0)
        self.assertTrue(ok_res["ok"])
        self.assertAlmostEqual(ok_res["total_gib"], 18.0)
        self.assertAlmostEqual(ok_res["free_gib"], 16.0)

        low_res = checks.check_sysfs_gtt(12217565184, 1329721344, min_total_gib=14.0)
        self.assertFalse(low_res["ok"])
        self.assertIn("11.38 GiB", low_res["error"])

        neg_res = checks.check_sysfs_gtt(-1, 0)
        self.assertFalse(neg_res["ok"])

    def test_read_sysfs_gtt_from_temp_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dev_dir = Path(tmp) / "card1" / "device"
            dev_dir.mkdir(parents=True)
            (dev_dir / "mem_info_gtt_total").write_text(f"{18 * GiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_used").write_text(f"{1 * GiB}\n", encoding="utf-8")

            res = checks.read_sysfs_gtt(tmp, min_total_gib=18.0)
            self.assertTrue(res["ok"])
            self.assertEqual(res["card"], "card1")
            self.assertAlmostEqual(res["total_gib"], 18.0)
            self.assertAlmostEqual(res["used_gib"], 1.0)
            self.assertAlmostEqual(res["free_gib"], 17.0)

    def test_read_sysfs_gtt_missing_and_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = checks.read_sysfs_gtt(tmp)
            self.assertFalse(missing["ok"])

            dev_dir = Path(tmp) / "card0" / "device"
            dev_dir.mkdir(parents=True)
            (dev_dir / "mem_info_gtt_total").write_text("not-an-int\n", encoding="utf-8")
            bad = checks.read_sysfs_gtt(tmp)
            self.assertFalse(bad["ok"])

        absent = checks.read_sysfs_gtt("/nonexistent/drm/path")
        self.assertFalse(absent["ok"])


class DiskFreeTests(unittest.TestCase):
    def test_sequential_mode(self) -> None:
        self.assertTrue(checks.check_disk_free(45 * GiB, mode="sequential")["ok"])
        self.assertTrue(checks.check_disk_free(50 * GiB, mode="sequential")["ok"])
        low = checks.check_disk_free(int(16.28 * GiB), mode="sequential")
        self.assertFalse(low["ok"])
        self.assertTrue(low["safety_floor_ok"])

    def test_concurrent_mode(self) -> None:
        self.assertTrue(checks.check_disk_free(75 * GiB, mode="concurrent")["ok"])
        self.assertFalse(checks.check_disk_free(60 * GiB, mode="concurrent")["ok"])

    def test_safety_floor_and_invalid_mode(self) -> None:
        critical = checks.check_disk_free(5 * GiB, mode="sequential")
        self.assertFalse(critical["ok"])
        self.assertFalse(critical["safety_floor_ok"])
        self.assertIn("safety floor", critical["error"])

        with self.assertRaises(ValueError):
            checks.check_disk_free(50 * GiB, mode="invalid")


class InferenceSliceTests(unittest.TestCase):
    def test_repo_agent_inference_slice_passes(self) -> None:
        unit_text = (REPO / "setup" / "agent-inference.slice").read_text(encoding="utf-8")
        res = checks.check_inference_slice(unit_text)
        self.assertTrue(res["ok"], res)
        self.assertTrue(res["memory_accounting"])
        self.assertAlmostEqual(res["memory_high_gib"], 16.5)
        self.assertAlmostEqual(res["memory_max_gib"], 17.5)

    def test_systemctl_show_output_passes(self) -> None:
        show_text = (
            f"MemoryAccounting=yes\n"
            f"MemoryHigh={int(16.5 * GiB)}\n"
            f"MemoryMax={int(17.5 * GiB)}\n"
        )
        self.assertTrue(checks.check_inference_slice(show_text)["ok"])

    def test_rejects_bad_slice_configs(self) -> None:
        no_acct = "MemoryAccounting=no\nMemoryHigh=16.5G\nMemoryMax=17.5G\n"
        self.assertFalse(checks.check_inference_slice(no_acct)["ok"])

        inf_max = "MemoryAccounting=yes\nMemoryHigh=16.5G\nMemoryMax=infinity\n"
        self.assertFalse(checks.check_inference_slice(inf_max)["ok"])

        too_high = "MemoryAccounting=yes\nMemoryHigh=16.5G\nMemoryMax=19G\n"
        self.assertFalse(checks.check_inference_slice(too_high)["ok"])

        inverted = "MemoryAccounting=yes\nMemoryHigh=17.5G\nMemoryMax=16.5G\n"
        self.assertFalse(checks.check_inference_slice(inverted)["ok"])


class HybridCliTests(unittest.TestCase):
    def test_cli_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vk_path = Path(tmp) / "vulkan.txt"
            vk_path.write_text(MULTI_GPU_VULKANINFO, encoding="utf-8")
            code, out = _run_cli(["vulkaninfo-gpu", str(vk_path)])
            self.assertEqual(code, 0)
            self.assertIn("PASS vulkan_gpu0", out)

            vk_bad = Path(tmp) / "vulkan_bad.txt"
            vk_bad.write_text(LLVMPIPE_ONLY_VULKANINFO, encoding="utf-8")
            code, out = _run_cli(["vulkaninfo-gpu", str(vk_bad)])
            self.assertEqual(code, 1)
            self.assertIn("FAIL vulkan_gpu0", out)

            dev_dir = Path(tmp) / "drm" / "card1" / "device"
            dev_dir.mkdir(parents=True)
            (dev_dir / "mem_info_gtt_total").write_text(f"{18 * GiB}\n", encoding="utf-8")
            (dev_dir / "mem_info_gtt_used").write_text(f"{512 * 1024**2}\n", encoding="utf-8")
            code, out = _run_cli(["gtt", "--drm-root", str(Path(tmp) / "drm"), "--min-total-gib", "18"])
            self.assertEqual(code, 0)
            self.assertIn("PASS sysfs_gtt", out)

            code, out = _run_cli(["disk", "--mode", "sequential", "--free-bytes", str(50 * GiB)])
            self.assertEqual(code, 0)
            self.assertIn("PASS disk_free", out)

            code, out = _run_cli(["disk", "--mode", "concurrent", "--free-bytes", str(50 * GiB)])
            self.assertEqual(code, 1)
            self.assertIn("FAIL disk_free", out)

            slice_path = REPO / "setup" / "agent-inference.slice"
            code, out = _run_cli(["inference-slice", str(slice_path)])
            self.assertEqual(code, 0)
            self.assertIn("PASS inference_slice", out)

    def test_direct_script_invocation(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO / "setup" / "checks.py"),
                "disk",
                "--mode",
                "sequential",
                "--free-bytes",
                str(46 * GiB),
            ],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("PASS disk_free", proc.stdout)


class ShellScriptsTests(unittest.TestCase):
    SCRIPTS = (
        REPO / "setup" / "install-hybrid-slices.sh",
        REPO / "setup" / "verify-hybrid.sh",
        REPO / "setup" / "verify-egress.sh",
    )

    def test_bash_syntax_and_executable(self) -> None:
        for script in self.SCRIPTS:
            with self.subTest(script=script.name):
                self.assertTrue(script.exists())
                self.assertTrue(os.access(script, os.X_OK), f"{script} must be executable")
                proc = subprocess.run(
                    ["bash", "-n", str(script)],
                    cwd=REPO,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_install_hybrid_slices_dry_run(self) -> None:
        proc = subprocess.run(
            ["bash", str(REPO / "setup" / "install-hybrid-slices.sh")],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("dry-run", proc.stdout)
        self.assertIn("/etc/systemd/system/agent-inference.slice", proc.stdout)
        self.assertIn("daemon-reload", proc.stdout)

    def test_verify_hybrid_dry_run_and_fixtures(self) -> None:
        dry = subprocess.run(
            ["bash", str(REPO / "setup" / "verify-hybrid.sh"), "--dry-run"],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, dry.stdout + dry.stderr)
        self.assertIn("PHASE 0 HYBRID: PASS", dry.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            vk = tmp_path / "vulkan.txt"
            vk.write_text(MULTI_GPU_VULKANINFO, encoding="utf-8")

            drm = tmp_path / "drm" / "card1" / "device"
            drm.mkdir(parents=True)
            (drm / "mem_info_gtt_total").write_text(f"{18 * GiB}\n", encoding="utf-8")
            (drm / "mem_info_gtt_used").write_text(f"{1 * GiB}\n", encoding="utf-8")

            accel = tmp_path / "accel0"
            accel.write_text("", encoding="utf-8")

            fake_llama = tmp_path / "llama-server"
            fake_llama.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_llama.chmod(0o755)

            fake_flm = tmp_path / "flm"
            fake_flm.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_flm.chmod(0o755)

            proc = subprocess.run(
                [
                    "bash",
                    str(REPO / "setup" / "verify-hybrid.sh"),
                    "--vulkaninfo",
                    str(vk),
                    "--drm-root",
                    str(tmp_path / "drm"),
                    "--min-gtt-gib",
                    "18",
                    "--disk-mode",
                    "sequential",
                    "--disk-free-bytes",
                    str(50 * GiB),
                    "--slice-file",
                    str(REPO / "setup" / "agent-inference.slice"),
                    "--accel-dev",
                    str(accel),
                    "--llama-server-bin",
                    str(fake_llama),
                    "--flm-bin",
                    str(fake_flm),
                ],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            self.assertIn("PASS vulkan_gpu0", proc.stdout)
            self.assertIn("PASS sysfs_gtt", proc.stdout)
            self.assertIn("PASS disk_free", proc.stdout)
            self.assertIn("PASS inference_slice", proc.stdout)
            self.assertIn("PASS dev_accel", proc.stdout)
            self.assertIn("PASS llama_server", proc.stdout)
            self.assertIn("PASS flm_bin", proc.stdout)
            self.assertIn("PASS flm_validate", proc.stdout)
            self.assertIn("PHASE 0 HYBRID: PASS", proc.stdout)

    def test_verify_egress_dry_run_and_check_unit(self) -> None:
        dry = subprocess.run(
            ["bash", str(REPO / "setup" / "verify-egress.sh")],
            cwd=REPO,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("dry-run", dry.stdout)
        self.assertIn("IPAddressDeny=any", dry.stdout)

        with tempfile.TemporaryDirectory() as tmp:
            good_unit = Path(tmp) / "flm-serve.service"
            good_unit.write_text(
                "[Service]\n"
                "IPAccounting=yes\n"
                "IPAddressDeny=any\n"
                "IPAddressAllow=localhost\n"
                "IPEgressBytes=0\n",
                encoding="utf-8",
            )
            proc_good = subprocess.run(
                ["bash", str(REPO / "setup" / "verify-egress.sh"), "--check-unit", str(good_unit)],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_good.returncode, 0, proc_good.stdout + proc_good.stderr)
            self.assertIn("EGRESS CHECK: PASS", proc_good.stdout)

            bad_unit = Path(tmp) / "bad-flm.service"
            bad_unit.write_text(
                "[Service]\n"
                "IPAccounting=yes\n"
                "IPAddressDeny=any\n"
                "IPAddressAllow=0.0.0.0/0\n"
                "IPEgressBytes=42\n",
                encoding="utf-8",
            )
            proc_bad = subprocess.run(
                ["bash", str(REPO / "setup" / "verify-egress.sh"), "--check-unit", str(bad_unit)],
                cwd=REPO,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 1, proc_bad.stdout)
            self.assertIn("FAIL ip_address_allow", proc_bad.stdout)
            self.assertIn("FAIL ip_egress_bytes", proc_bad.stdout)
            self.assertIn("EGRESS CHECK: FAIL", proc_bad.stdout)


if __name__ == "__main__":
    unittest.main()
