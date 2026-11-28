import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from setup import checks
from setup.swapfile import creation_strategy

GiB = 1024 ** 3

VULKANINFO = """\
VkPhysicalDeviceMemoryProperties:
=================================
memoryHeaps: count = 2
\tmemoryHeaps[0]:
\t\tsize   = 25769803776 (0x600000000) (24.00 GiB)
\t\tbudget = 0
\t\tusage  = 0
\t\tflags: count = 1
\t\t\tMEMORY_HEAP_DEVICE_LOCAL_BIT
\tmemoryHeaps[1]:
\t\tsize   = 21474836480 (0x500000000) (20.00 GiB)
\t\tbudget = 0
\t\tusage  = 0
\t\tflags: count = 1
\t\t\tMEMORY_HEAP_DEVICE_LOCAL_BIT
"""

VULKANINFO_SMALL = """\
memoryHeaps: count = 1
\tmemoryHeaps[0]:
\t\tsize   = 536870912 (0x20000000) (512.00 MiB)
\t\tbudget = 0
\t\tusage  = 0
"""

SWAPON = """\
NAME       TYPE      SIZE   USED PRIO
/dev/zram0 partition    6G     0  100
/swapfile  file         8G     0   10
"""

SWAPON_ZRAM_ONLY = """\
NAME       TYPE      SIZE USED PRIO
/dev/zram0 partition   6G    0  100
"""

CMDLINE = (
    "BOOT_IMAGE=/vmlinuz-linux root=UUID=0000-1111 rw quiet "
    "ttm.pages_limit=5242880 ttm.page_pool_size=5242880\n"
)

SYSTEMCTL_SHOW = "MemoryHigh=4831838208\nMemoryMax=5368709120\n"

PROC_LIMITS = """\
Limit                     Soft Limit           Hard Limit           Units
Max cpu time              unlimited            unlimited            seconds
Max locked memory         unlimited            unlimited            bytes
Max open files            1024                 524288               files
"""

PROC_LIMITS_SMALL = """\
Limit                     Soft Limit           Hard Limit           Units
Max locked memory         65536                65536                bytes
"""


def _run_cli(argv):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = checks.main(argv)
    return code, buffer.getvalue()


class SizeTests(unittest.TestCase):
    def test_units(self):
        self.assertEqual(checks.parse_size("8589934592"), 8589934592)
        self.assertEqual(checks.parse_size("8G"), 8 * GiB)
        self.assertEqual(checks.parse_size("8 GiB"), 8 * GiB)
        self.assertEqual(checks.parse_size("512M"), 512 * 1024 ** 2)
        self.assertEqual(checks.parse_size("1.5GiB"), int(1.5 * GiB))
        self.assertEqual(checks.parse_size("0"), 0)

    def test_rejects_garbage(self):
        for token in ("", "eight", "8X", "infinity", "1,2,3"):
            with self.subTest(token=token):
                with self.assertRaises(ValueError):
                    checks.parse_size(token)


class VulkanTests(unittest.TestCase):
    def test_parse_heaps(self):
        self.assertEqual(
            checks.parse_vulkaninfo(VULKANINFO),
            [25769803776, 21474836480],
        )

    def test_report_passes_at_20_gib(self):
        report = checks.vulkan_report(VULKANINFO, min_gib=19.0)
        self.assertTrue(report["ok"])
        self.assertEqual(report["max_bytes"], 25769803776)
        self.assertAlmostEqual(report["max_gib"], 24.0)

    def test_small_heap_fails(self):
        report = checks.vulkan_report(VULKANINFO_SMALL, min_gib=19.0)
        self.assertFalse(report["ok"])
        self.assertEqual(report["heaps"], [536870912])

    def test_missing_heaps_fails(self):
        report = checks.vulkan_report("VkResult = VK_SUCCESS\n")
        self.assertFalse(report["ok"])
        self.assertEqual(report["heaps"], [])


class SwaponTests(unittest.TestCase):
    def test_parse_rows(self):
        entries = checks.parse_swapon(SWAPON)
        self.assertEqual(len(entries), 2)
        self.assertEqual(entries[0]["name"], "/dev/zram0")
        self.assertEqual(entries[0]["size"], 6 * GiB)
        self.assertEqual(entries[1]["priority"], 10)

    def test_report_passes(self):
        report = checks.swap_report(SWAPON)
        self.assertTrue(report["ok"])
        self.assertTrue(report["zram_ok"])
        self.assertTrue(report["disk_ok"])

    def test_missing_disk_swap_fails(self):
        report = checks.swap_report(SWAPON_ZRAM_ONLY)
        self.assertFalse(report["ok"])
        self.assertTrue(report["zram_ok"])
        self.assertFalse(report["disk_ok"])

    def test_wrong_priority_fails(self):
        text = "NAME TYPE SIZE USED PRIO\n/dev/zram0 partition 6G 0 50\n"
        report = checks.swap_report(text)
        self.assertFalse(report["zram_ok"])

    def test_bytes_output(self):
        text = (
            "NAME TYPE SIZE USED PRIO\n"
            "/dev/zram0 partition 6442450944 0 100\n"
            "/swapfile file 8589934592 0 10\n"
        )
        report = checks.swap_report(text)
        self.assertTrue(report["ok"])


class CmdlineTests(unittest.TestCase):
    def test_parse(self):
        params = checks.parse_cmdline("rw quiet ttm.pages_limit=1 root=/dev/x\n")
        self.assertEqual(params["ttm.pages_limit"], "1")
        self.assertEqual(params["root"], "/dev/x")
        self.assertEqual(params["rw"], "")

    def test_report_passes(self):
        report = checks.ttm_report(CMDLINE)
        self.assertTrue(report["ok"])
        self.assertEqual(report["pages_limit"], "5242880")
        self.assertEqual(report["page_pool_size"], "5242880")

    def test_missing_or_wrong_param_fails(self):
        self.assertFalse(checks.ttm_report("rw quiet\n")["ok"])
        self.assertFalse(
            checks.ttm_report("ttm.pages_limit=1048576 ttm.page_pool_size=5242880\n")["ok"]
        )

    def test_missing_params_warn_when_vulkan_heap_passes(self):
        report = checks.ttm_report("rw quiet\n", vulkan_ok=True)
        self.assertEqual(report["status"], "warn")
        self.assertTrue(report["ok"])

    def test_ttm_fails_when_parameters_and_heap_are_missing(self):
        report = checks.ttm_report("rw quiet\n", vulkan_ok=False)
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["ok"])

    def test_wrong_params_warn_when_heap_passes(self):
        report = checks.ttm_report("ttm.pages_limit=1 ttm.page_pool_size=1\n", vulkan_ok=True)
        self.assertEqual(report["status"], "warn")


class SliceTests(unittest.TestCase):
    def test_parse(self):
        values = checks.parse_systemctl_show(SYSTEMCTL_SHOW)
        self.assertEqual(values["MemoryMax"], "5368709120")

    def test_report_passes(self):
        report = checks.slice_report(SYSTEMCTL_SHOW)
        self.assertTrue(report["ok"])
        self.assertEqual(report["memory_max"], 5 * GiB)
        self.assertEqual(report["memory_high"], int(4.5 * GiB))

    def test_infinity_fails(self):
        report = checks.slice_report("MemoryHigh=4831838208\nMemoryMax=infinity\n")
        self.assertFalse(report["ok"])
        self.assertFalse(report["max_ok"])

    def test_too_high_fails(self):
        report = checks.slice_report("MemoryMax=6442450944\n")
        self.assertFalse(report["ok"])
        self.assertFalse(report["max_ok"])

    def test_memory_high_optional(self):
        report = checks.slice_report("MemoryMax=5368709120\n")
        self.assertTrue(report["ok"])


class MemlockTests(unittest.TestCase):
    def test_unlimited_passes(self):
        report = checks.memlock_report(PROC_LIMITS)
        self.assertTrue(report["ok"])
        self.assertEqual(report["soft"], "unlimited")

    def test_small_limit_fails(self):
        report = checks.memlock_report(PROC_LIMITS_SMALL)
        self.assertFalse(report["ok"])
        self.assertEqual(report["soft"], "65536")

    def test_numeric_gib_passes(self):
        text = "Max locked memory         2097152              2097152              bytes\n"
        self.assertTrue(checks.memlock_report(text)["ok"])


class SwapfileStrategyTests(unittest.TestCase):
    def test_btrfs_uses_mkswapfile_when_available(self):
        self.assertEqual(creation_strategy("btrfs", True, True), "btrfs-mkswapfile")

    def test_btrfs_falls_back_to_nocow_when_mkswapfile_absent(self):
        self.assertEqual(creation_strategy("btrfs", False, True), "btrfs-nocow-fallocate")

    def test_btrfs_without_nocow_tool_is_rejected(self):
        with self.assertRaises(ValueError):
            creation_strategy("btrfs", False, False)

    def test_ext4_uses_fallocate(self):
        self.assertEqual(creation_strategy("ext4", False, False), "fallocate")


class CliTests(unittest.TestCase):
    def write(self, directory, name, text):
        path = Path(directory) / name
        path.write_text(text, encoding="utf-8")
        return str(path)

    def test_vulkaninfo_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            good = self.write(directory, "good.txt", VULKANINFO)
            code, output = _run_cli(["vulkaninfo", good])
            self.assertEqual(code, 0)
            self.assertIn("PASS vulkan_heap", output)

            bad = self.write(directory, "bad.txt", VULKANINFO_SMALL)
            code, output = _run_cli(["vulkaninfo", bad])
            self.assertEqual(code, 1)
            self.assertIn("FAIL vulkan_heap", output)

    def test_swapon_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "swapon.txt", SWAPON)
            code, output = _run_cli(["swapon", path])
            self.assertEqual(code, 0)
            self.assertIn("PASS zram_swap", output)
            self.assertIn("PASS disk_swap", output)

    def test_cmdline_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "cmdline.txt", CMDLINE)
            code, output = _run_cli(["cmdline", path])
            self.assertEqual(code, 0)
            self.assertIn("PASS ttm_cmdline", output)

    def test_cmdline_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "cmdline.txt", "rw quiet\n")
            code, output = _run_cli(["cmdline", path])
            self.assertEqual(code, 1)
            self.assertIn("FAIL ttm_cmdline", output)

    def test_cmdline_warns_with_good_vulkan_heap(self):
        with tempfile.TemporaryDirectory() as directory:
            cmdline = self.write(directory, "cmdline.txt", "rw quiet\n")
            vulkan = self.write(directory, "vulkan.txt", VULKANINFO)
            code, output = _run_cli(["cmdline", cmdline, "--vulkan-file", vulkan])
            self.assertEqual(code, 0)
            self.assertIn("WARN ttm_cmdline", output)

    def test_slice_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "slice.txt", SYSTEMCTL_SHOW)
            code, output = _run_cli(["slice", path])
            self.assertEqual(code, 0)
            self.assertIn("PASS slice_memory_max", output)
            self.assertIn("PASS slice_memory_high", output)

    def test_memlock_pass(self):
        with tempfile.TemporaryDirectory() as directory:
            path = self.write(directory, "limits.txt", PROC_LIMITS)
            code, output = _run_cli(["memlock", path])
            self.assertEqual(code, 0)
            self.assertIn("PASS memlock", output)


if __name__ == "__main__":
    unittest.main()
