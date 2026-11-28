import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest

from hw.thermal_watch import run_guard


class ThermalWatchTests(unittest.TestCase):
    def test_hot_reading_aborts_and_kills_wrapped_process_group(self):
        repo = Path(__file__).resolve().parents[2]
        (repo / "hw" / "logs").mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="thermal-test-", dir=repo / "hw" / "logs") as tmp:
            root = Path(tmp)
            hwmon = root / "fake-hwmon"
            sensor = hwmon / "hwmon0"
            sensor.mkdir(parents=True)
            (sensor / "name").write_text("k10temp\n", encoding="utf-8")
            (sensor / "temp1_label").write_text("Tctl\n", encoding="utf-8")
            (sensor / "temp1_input").write_text("45000\n", encoding="ascii")
            (sensor / "temp1_crit").write_text("100000\n", encoding="ascii")

            child_pid_file = root / "grandchild.pid"
            code = (
                "import subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
                "open(sys.argv[1],'w').write(str(p.pid)); "
                "open(sys.argv[2],'w').write('96000'); time.sleep(60)"
            )
            started = time.monotonic()
            status = run_guard(root / "phase", [sys.executable, "-c", code, str(child_pid_file), str(sensor / "temp1_input")],
                               hwmon_root=hwmon, interval=0.02)
            self.assertEqual(status, 86)
            self.assertLess(time.monotonic() - started, 4.0)
            self.assertTrue((root / "phase" / "ABORTED_THERMAL").exists())
            self.assertIn("reading_c=96.0", (root / "phase" / "ABORTED_THERMAL").read_text())
            self.assertTrue((root / "phase" / "temps.csv").exists())

            pid = int(child_pid_file.read_text(encoding="ascii"))
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                try:
                    stat = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
                    if stat.rsplit(")", 1)[1].split()[0] == "Z":
                        break
                except FileNotFoundError:
                    break
                time.sleep(0.02)
            else:
                self.fail("grandchild process remained alive after thermal abort")


if __name__ == "__main__":
    unittest.main()
