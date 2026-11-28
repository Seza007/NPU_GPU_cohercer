"""Tests for benchmark wrapper scripts; synthetic stubs only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


class WrapperDryRunTests(unittest.TestCase):
    def test_llama_bench_dry_run_prints_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "synthetic.gguf"
            model.write_text("synthetic placeholder", encoding="utf-8")
            proc = subprocess.run(
                [
                    "bash", "bench/run_llama_bench.sh", "-m", str(model),
                    "--ngl", "99", "-p", "8192", "-n", "128", "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("bench/results/<test>-<timestamp>.json", proc.stdout)
        self.assertIn("llama-bench -m", proc.stdout)
        self.assertIn("sample-sensors", proc.stdout)

    def test_flm_dry_run_prints_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "synthetic-prompt.txt"
            prompt.write_text("synthetic benchmark prompt " * 100, encoding="utf-8")
            proc = subprocess.run(
                [
                    "bash", "bench/run_flm.sh", "--model", "synthetic:model",
                    "--prompt-file", str(prompt), "--dry-run", "--", "--verbose",
                ],
                cwd=ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("bench/results/<test>-<timestamp>.json", proc.stdout)
        self.assertIn("flm run synthetic:model", proc.stdout)
        self.assertIn("--verbose", proc.stdout)
        self.assertIn("sample-sensors", proc.stdout)


class WrapperInstantBenchmarkSamplerTests(unittest.TestCase):
    def _create_stubs(self, tmp_path: Path):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()

        sensors_stub = bin_dir / "sensors"
        sensors_stub.write_text(
            "#!/usr/bin/env bash\n"
            "printf '{\"k10temp-pci-00c3\": {\"Tctl\": {\"temp1_input\": 68.5}}, "
            "\"amdgpu-pci-0300\": {\"edge\": {\"temp1_input\": 59.0}}}\\n'\n",
            encoding="utf-8",
        )
        sensors_stub.chmod(0o755)

        llama_stub = bin_dir / "llama-bench"
        llama_stub.write_text(
            "#!/usr/bin/env bash\n"
            "printf '[{\"n_prompt\": 8192, \"n_gen\": 0, \"avg_ts\": 550.0, "
            "\"avg_ns\": 14894545, \"stddev_ts\": 10.0, \"n_gpu_layers\": 99, "
            "\"model_type\": \"4B\", \"backend\": \"Vulkan\"}]\\n'\n",
            encoding="utf-8",
        )
        llama_stub.chmod(0o755)

        flm_stub = bin_dir / "flm"
        flm_stub.write_text(
            "#!/usr/bin/env bash\n"
            "printf 'Prefill: 110.0 tok/s\\ndecode speed: 22.0 tokens/s\\n'\n",
            encoding="utf-8",
        )
        flm_stub.chmod(0o755)

        pid_log = tmp_path / "sampler_pids.txt"
        python_wrapper = bin_dir / "track_python.sh"
        python_wrapper.write_text(
            f"#!/usr/bin/env bash\n"
            f'if [[ "$1" == "-m" && "$2" == "bench.parse" && "$3" == "sample-sensors" ]]; then\n'
            f'  printf "%s\\n" "$$" >> "{pid_log}"\n'
            f"fi\n"
            f'exec {sys.executable} "$@"\n',
            encoding="utf-8",
        )
        python_wrapper.chmod(0o755)

        env = dict(os.environ)
        env["PATH"] = f"{bin_dir}:{env.get('PATH', '')}"
        env["PYTHON"] = str(python_wrapper)
        return env, pid_log

    def test_llama_bench_instant_stub_records_peak_temp_and_stops_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env, pid_log = self._create_stubs(tmp_path)
            model = tmp_path / "model.gguf"
            model.write_bytes(b"synthetic llama model")
            out_dir = tmp_path / "results"

            proc = subprocess.run(
                [
                    "bash", "bench/run_llama_bench.sh",
                    "-m", str(model),
                    "--test", "instant-llama",
                    "--out-dir", str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

            results = list(out_dir.glob("*.json"))
            self.assertEqual(len(results), 1)
            data = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertIsNotNone(data.get("peak_temp_c"))
            self.assertEqual(data["peak_temp_c"], 68.5)
            self.assertEqual(data["temp_source"], "cpu_tctl")
            self.assertEqual(data["temps"], {"cpu_tctl": 68.5, "gpu_edge": 59.0})

            pids = [line.strip() for line in pid_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(len(pids) >= 1, "Expected at least one sampler PID to be logged")
            for pid_str in pids:
                pid = int(pid_str)
                with self.assertRaises(OSError, msg=f"PID {pid} should not be alive"):
                    os.kill(pid, 0)

    def test_flm_instant_stub_records_peak_temp_and_stops_sampler(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env, pid_log = self._create_stubs(tmp_path)
            prompt = tmp_path / "prompt.txt"
            prompt.write_text("synthetic flm prompt " * 20, encoding="utf-8")
            out_dir = tmp_path / "results"

            proc = subprocess.run(
                [
                    "bash", "bench/run_flm.sh",
                    "--model", "synthetic:model",
                    "--prompt-file", str(prompt),
                    "--test", "instant-flm",
                    "--out-dir", str(out_dir),
                ],
                cwd=ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}")

            results = list(out_dir.glob("*.json"))
            self.assertEqual(len(results), 1)
            data = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertIsNotNone(data.get("peak_temp_c"))
            self.assertEqual(data["peak_temp_c"], 68.5)
            self.assertEqual(data["temp_source"], "cpu_tctl")
            self.assertEqual(data["temps"], {"cpu_tctl": 68.5, "gpu_edge": 59.0})

            pids = [line.strip() for line in pid_log.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(len(pids) >= 1, "Expected at least one sampler PID to be logged")
            for pid_str in pids:
                pid = int(pid_str)
                with self.assertRaises(OSError, msg=f"PID {pid} should not be alive"):
                    os.kill(pid, 0)


if __name__ == "__main__":
    unittest.main()
