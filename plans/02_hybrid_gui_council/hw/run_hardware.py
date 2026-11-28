#!/usr/bin/env python3
"""Run the laptop plan's safe, local Phase 0-6 checks under thermal_guard."""
from __future__ import annotations

import csv
import datetime as dt
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hw.thermal_watch import _append, snapshot

LOG_ROOT = ROOT / "hw" / "logs"


class HardwareRun:
    def __init__(self) -> None:
        self.run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.root = LOG_ROOT / self.run_id
        self.root.mkdir(parents=True, exist_ok=False)
        self.phases: list[dict[str, object]] = []
        self.thermal_abort = False
        self.sensor_error: str | None = None

    def command(self, phase: int, name: str, argv: list[str], *, env_extra: dict[str, str] | None = None,
                timeout: float | None = None) -> tuple[int, Path, float]:
        step = self.root / f"phase-{phase}" / name
        step.mkdir(parents=True, exist_ok=True)
        (step / "tmp").mkdir(exist_ok=True)
        log = step / "command.log"
        env = os.environ.copy()
        env["TMPDIR"] = str(step / "tmp")
        if env_extra:
            env.update(env_extra)
        wrapped = ["bash", str(ROOT / "hw" / "thermal_guard.sh"), str(step), "--", *argv]
        started = time.monotonic()
        with log.open("w", encoding="utf-8") as output:
            try:
                result = subprocess.run(wrapped, cwd=ROOT, env=env, stdout=output,
                                        stderr=subprocess.STDOUT, timeout=timeout)
                status = result.returncode
            except subprocess.TimeoutExpired:
                # The watchdog process itself is stopped only after its own session is
                # signalled. A step timeout is not currently used for hardware loads.
                status = 124
                output.write("\nrunner timeout\n")
        duration = time.monotonic() - started
        if status == 86 or (step / "ABORTED_THERMAL").exists():
            self.thermal_abort = True
            self.wait_after_abort(step)
        return status, log, duration

    def wait_after_abort(self, step: Path) -> None:
        # No test is started after this point; cool the CPU below 70C as requested.
        print("Thermal abort recorded. Waiting for CPU below 70C; no further tests will run.", flush=True)
        helper = [sys.executable, str(ROOT / "hw" / "thermal_watch.py"), "--logdir", str(step), "--cooldown"]
        with (step / "cooldown.log").open("w", encoding="utf-8") as output:
            try:
                subprocess.run(helper, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False)
            except KeyboardInterrupt:
                output.write("cooldown interrupted by operator\n")

    def cool_before(self, phase: int, limit: float = 65.0, timeout: float = 120.0) -> bool:
        path = self.root / f"cooldown-before-phase-{phase}"
        path.mkdir(parents=True, exist_ok=True)
        deadline_message = False
        started = time.monotonic()
        while True:
            rows = snapshot()
            if not rows:
                self.sensor_error = "supported hwmon sensors became unreadable during cooldown"
                return False
            _append(path, rows)
            relevant = [float(row["temp_c"]) for row in rows if row["category"] in {"cpu", "gpu"}]
            if relevant and max(relevant) < limit:
                return True
            if time.monotonic() - started >= timeout:
                self.sensor_error = f"CPU/GPU did not idle-cool below {limit:.0f}C within {timeout:.0f}s; next phase not started"
                return False
            if not deadline_message:
                print(f"Idle cooling before Phase {phase}: waiting for CPU/GPU below {limit:.0f}C.", flush=True)
                deadline_message = True
            time.sleep(2.0)

    @staticmethod
    def peak_temps(phase_dir: Path) -> dict[str, float]:
        peaks: dict[str, float] = {}
        for path in phase_dir.rglob("temps.csv"):
            try:
                with path.open(newline="", encoding="utf-8") as handle:
                    for row in csv.DictReader(handle):
                        category = row.get("category", "")
                        try:
                            value = float(row["temp_c"])
                        except (ValueError, KeyError):
                            continue
                        peaks[category] = max(peaks.get(category, float("-inf")), value)
            except OSError:
                continue
        return peaks

    def add_phase(self, number: int, status: str, reason: str, steps: list[dict[str, object]] | None = None,
                  started: float | None = None) -> None:
        phase_dir = self.root / f"phase-{number}"
        peaks = self.peak_temps(phase_dir) if phase_dir.exists() else {}
        duration = time.monotonic() - started if started is not None else 0.0
        self.phases.append({"number": number, "status": status, "reason": reason,
                            "duration": duration, "peaks": peaks, "steps": steps or []})

    def skip(self, phase: int, reason: str, command: str = "") -> dict[str, object]:
        return {"name": "live exit test", "status": "SKIPPED", "reason": reason, "command": command}

    def skip_remaining(self, first: int, reason: str) -> None:
        for number in range(first, 7):
            self.add_phase(number, "SKIPPED", reason)
        self.write_summary()

    def run_guarded(self, phase: int, name: str, argv: list[str], *, env_extra: dict[str, str] | None = None) -> dict[str, object]:
        if self.thermal_abort:
            return self.skip(phase, "not started because an earlier step thermally aborted")
        status, log, duration = self.command(phase, name, argv, env_extra=env_extra)
        label = "PASS" if status == 0 else "FAIL"
        reason = "completed successfully" if status == 0 else f"exit status {status}; see {log.relative_to(ROOT)}"
        if status == 86:
            label, reason = "FAIL", f"THERMAL ABORT; see {log.parent / 'ABORTED_THERMAL'}"
        elif status == 125:
            label, reason = "SKIPPED", "guard could not read supported hwmon sensors"
        return {"name": name, "status": label, "reason": reason, "command": shlex.join(argv), "duration": duration}

    def write_summary(self) -> None:
        path = self.root / "SUMMARY.md"
        lines = [f"# Hardware exit run — {self.run_id}", "", "Device: Ryzen AI 7 350 laptop (per task brief).",
                 "Thermal sampling: hwmon every 2 seconds; warn CPU/GPU ≥88°C; abort ≥95°C, sensor crit, or 3 consecutive readings ≥92°C.",
                 "All test inputs are synthetic; Phase 4 uses mock mode; no cloud requests or setup changes are made.",
                 f"Thermal abort occurred: **{'YES' if self.thermal_abort else 'NO'}**", "",
                 "| Phase | Result | Duration | Peak CPU | Peak GPU | Peak NVMe | Reason |", "|---:|---|---:|---:|---:|---:|---|"]
        for phase in self.phases:
            peaks = phase["peaks"]
            def fmt(key: str) -> str:
                return f"{peaks[key]:.1f}°C" if key in peaks else "—"
            reason = str(phase["reason"]).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| {phase['number']} | **{phase['status']}** | {phase['duration']:.1f}s | {fmt('cpu')} | {fmt('gpu')} | {fmt('nvme')} | {reason} |")
            for step in phase["steps"]:
                step_reason = str(step.get("reason", "")).replace("|", "\\|")
                lines.append(f"|  | {step['status']} — {step['name']} | {float(step.get('duration', 0.0)):.1f}s |  |  |  | {step_reason} |")
                if step.get("command"):
                    lines.append(f"|  | Command |  |  |  |  | `{step['command']}` |")
        lines += ["", f"Detailed logs: `{self.root.relative_to(ROOT)}/`", "", "## Thermal logs", "",
                  "Each guarded step has a `temps.csv` in long format with timestamp, sensor, category, temperature and crit values. Thermal aborts include `ABORTED_THERMAL`.", ""]
        path.write_text("\n".join(lines), encoding="utf-8")


def installed_flm_model(tag: str) -> bool:
    if not shutil.which("flm"):
        return False
    try:
        result = subprocess.run(["flm", "list", "--filter", "installed"], cwd=ROOT,
                                capture_output=True, text=True, timeout=15, check=False)
        return result.returncode == 0 and tag.lower() in result.stdout.lower()
    except (OSError, subprocess.TimeoutExpired):
        return False


def local_brain_healthy() -> bool:
    try:
        from common.config import load
        url = load()["brain"]["base_url"].rstrip("/")
        with urlopen(url.rsplit("/v1", 1)[0] + "/health", timeout=2) as response:
            return response.status == 200
    except Exception:
        return False


def main() -> int:
    run = HardwareRun()
    # First verify real sensors and test the abort machinery with a fake hot sensor.
    unit_log = run.root / "thermal-guard-unit.log"
    with unit_log.open("w", encoding="utf-8") as output:
        test_env = os.environ.copy()
        test_env["TMPDIR"] = str(run.root)
        result = subprocess.run([sys.executable, "-m", "unittest", "hw.tests.test_thermal_watch"],
                                cwd=ROOT, env=test_env, stdout=output, stderr=subprocess.STDOUT, check=False)
    print(f"Thermal watchdog unit test: {'PASS' if result.returncode == 0 else 'FAIL'} ({unit_log.relative_to(ROOT)})")

    sensor_log = run.root / "sensor-preflight.log"
    with sensor_log.open("w", encoding="utf-8") as output:
        preflight = subprocess.run([sys.executable, "hw/thermal_watch.py", "--logdir", str(run.root), "--check-sensors"],
                                   cwd=ROOT, stdout=output, stderr=subprocess.STDOUT, check=False)
    if preflight.returncode != 0:
        run.sensor_error = sensor_log.read_text(encoding="utf-8", errors="replace").strip()
        for number in range(0, 7):
            run.add_phase(number, "SKIPPED", f"thermal safety unavailable: {run.sensor_error}")
        run.write_summary()
        return 1
    _append(run.root / "preflight", snapshot())

    # Phase 0: read-only verifier; no setup apply, privileged operations, or caps.
    started = time.monotonic()
    step0 = run.run_guarded(0, "setup-verify", ["bash", "setup/verify.sh"])
    p0_pass = step0["status"] == "PASS"
    run.add_phase(0, "PASS" if p0_pass else step0["status"], str(step0["reason"]), [step0], started)
    if run.thermal_abort:
        run.add_phase(1, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2
    if not p0_pass:
        gate_reason = "Phase 0 failed; the build plan requires each preceding phase to pass before the next phase starts."
        skipped = {
            1: [
                ("Generate the synthetic prompt", "python3 -m bench.make_long_prompt --tokens 8192 -o hw/logs/<run-id>/bench-long-prompt.txt"),
                ("FLM NPU benchmark", "bash bench/run_flm.sh --model qwen3.5:4b --prompt-file hw/logs/<run-id>/bench-long-prompt.txt --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped"),
                ("Vulkan benchmark", "bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B --power-cap uncapped"),
                ("Capped and brain rows", "bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25"),
            ],
            2: [("Local brain tool-call exit", "python3 -m brain.toolcall_harness")],
            3: [("Synthetic memory package checks", "python3 -m unittest discover -s memory/tests -t ."),
                ("Live memory exit", "python3 -m memory.cli index --dir /path/to/project --dir /path/to/notes")],
            4: [("Synthetic-only mock evaluation", "python3 -m eval.run_eval --mode mock --denylist eval/data/denylist.synthetic.txt --out eval/results/phase4-mock.json")],
            5: [("Synthetic pair generation", "python3 -m cvector.pairs --output-dir cvector/data --count 120 --seed 0"),
                ("Model-backed cvector scale sweep", "bash cvector/scale_sweep.sh --execute --model models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --vector cvector/data/direction.gguf --denylist eval/data/denylist.local.txt --queries eval/data/queries.local.jsonl")],
            6: [("Hands unit checks", "python3 -m unittest discover -s hands/tests -t ."),
                ("One-week daily-use exit", "Complete one week of daily use; review local audit records and record failures in project_state.md.")],
        }
        for number in range(1, 7):
            items = [run.skip(number, gate_reason, command) for _, command in skipped[number]]
            for item, (name, _) in zip(items, skipped[number]):
                item["name"] = name
            run.add_phase(number, "SKIPPED", gate_reason, items)
        run.write_summary()
        return 1

    # Phase 1: only execute benchmarks when the previous phase passed and every
    # runtime/model is already installed. Never run FLM's pull command here.
    started = time.monotonic()
    steps1: list[dict[str, object]] = []
    cooled_for_phase1 = run.cool_before(1)
    if not cooled_for_phase1:
        run.add_phase(1, "SKIPPED", run.sensor_error or "could not idle-cool below 65C")
        run.skip_remaining(2, run.sensor_error or "stopped because required idle cooldown was not reached")
        return 1
    if not p0_pass:
        steps1.append(run.skip(1, "Phase 0 exit test did not pass; phase order gate applies."))
    elif not cooled_for_phase1:
        steps1.append(run.skip(1, run.sensor_error or "could not idle-cool below 65C"))
    else:
        prompt = run.root / "bench-long-prompt.txt"
        step = run.run_guarded(1, "make-synthetic-prompt", [sys.executable, "-m", "bench.make_long_prompt", "--tokens", "8192", "-o", str(prompt)])
        steps1.append(step)
        bench_out = run.root / "phase-1" / "bench-results"
        prompt_arg = str(prompt)
        llama_bin = bool(shutil.which("llama-bench"))
        llama_model = Path("models/qwen3.5-4b-q4_k_m.gguf").is_file()
        brain_model = Path("models/Qwen3.6-35B-A3B-IQ3_XXS.gguf").is_file()
        flm_4b = installed_flm_model("qwen3.5:4b")
        flm_mod = installed_flm_model("lfm2.5:1.2b")
        if flm_4b:
            for title, test, row, extra in (("baseline-npu", "baseline-npu", "baseline-npu", []),
                                             ("prefill-npu", "prefill-8k-npu", "prefill-npu", ["--", "--verbose"])):
                steps1.append(run.run_guarded(1, title, ["bash", "bench/run_flm.sh", "--model", "qwen3.5:4b", "--prompt-file", prompt_arg,
                    "--test", test, "--row", row, "--model-name", "Qwen3.5-4B", "--power-cap", "uncapped", "--out-dir", str(bench_out), *extra]))
        else:
            steps1.append(run.skip(1, "FLM qwen3.5:4b is not installed; the runner did not call flm pull.",
                f"bash bench/run_flm.sh --model qwen3.5:4b --prompt-file {prompt_arg} --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped"))
        if flm_mod:
            steps1.append(run.run_guarded(1, "mod-npu", ["bash", "bench/run_flm.sh", "--model", "lfm2.5:1.2b", "--prompt-file", prompt_arg,
                "--test", "mod", "--row", "mod", "--model-name", "LFM2.5-1.2B", "--out-dir", str(bench_out)]))
        else:
            steps1.append(run.skip(1, "FLM lfm2.5:1.2b is not installed; the runner did not call flm pull.",
                f"bash bench/run_flm.sh --model lfm2.5:1.2b --prompt-file {prompt_arg} --test mod --row mod --model-name LFM2.5-1.2B"))
        if llama_bin and llama_model:
            for title, test, row, prompt_tokens in (("baseline-vulkan", "baseline-vulkan", "baseline-vulkan", "0"),
                                                     ("prefill-vulkan", "prefill-8k-vulkan", "prefill-vulkan", "8192")):
                steps1.append(run.run_guarded(1, title, ["bash", "bench/run_llama_bench.sh", "-m", "models/qwen3.5-4b-q4_k_m.gguf", "--ngl", "99",
                    "-p", prompt_tokens, "-n", "128", "--test", test, "--row", row, "--model-name", "Qwen3.5-4B", "--power-cap", "uncapped", "--out-dir", str(bench_out)]))
        else:
            missing = "llama-bench binary is missing" if not llama_bin else "local Qwen3.5-4B GGUF is missing"
            steps1.append(run.skip(1, f"{missing}; Vulkan baseline/prefill rows skipped.",
                "bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B --power-cap uncapped"))
        if llama_bin and llama_model:
            steps1.append(run.skip(1, "25 W power cap cannot be verified read-only; capped row not run.",
                "bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 --test capped-vulkan --row capped-vulkan --model-name Qwen3.5-4B --power-cap 25"))
        if llama_bin and brain_model:
            steps1.append(run.skip(1, "25 W cap is unverified; the large brain model row was not run.",
                "bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25"))
        else:
            missing = "llama-bench binary is missing" if not llama_bin else "local Qwen3.6-35B-A3B GGUF is missing"
            steps1.append(run.skip(1, f"{missing}; brain row skipped.",
                "bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25"))
        if bench_out.exists():
            steps1.append(run.run_guarded(1, "benchmark-report", [sys.executable, "-m", "bench.report", "--results-dir", str(bench_out),
                "--markdown-out", str(run.root / "phase-1" / "benchmark-log.md")]))
    run.add_phase(1, "SKIPPED" if any(s["status"] == "SKIPPED" for s in steps1) else "PASS",
                  "benchmark exit test needs all seven rows; unavailable local prerequisites are listed below.", steps1, started)
    if run.thermal_abort:
        run.add_phase(2, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2

    # Phase 2: run the synthetic client tests. The 60-call hardware/model harness
    # only runs when a local llama-server is already healthy.
    if not run.cool_before(2):
        run.add_phase(2, "SKIPPED", run.sensor_error or "cooldown sensor failure")
        run.skip_remaining(3, run.sensor_error or "stopped because required idle cooldown was not reached")
        return 1
    started = time.monotonic()
    steps2 = [run.run_guarded(2, "brain-tests", [sys.executable, "-m", "unittest", "discover", "-s", "brain/tests", "-t", "."])]
    if p0_pass and run.phases[1]["status"] == "PASS" and local_brain_healthy():
        steps2.append(run.run_guarded(2, "toolcall-harness", [sys.executable, "-m", "brain.toolcall_harness"]))
    else:
        steps2.append(run.skip(2, "no healthy configured local llama-server, or Phase 0 did not pass; no server started.",
                               "python3 -m brain.toolcall_harness"))
    status2 = "PASS" if all(s["status"] == "PASS" for s in steps2) else ("FAIL" if any(s["status"] == "FAIL" for s in steps2) else "SKIPPED")
    run.add_phase(2, status2, "live exit requires 60/60 tool calls against the local brain; synthetic tests are reported separately.", steps2, started)
    if run.thermal_abort:
        run.add_phase(3, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2

    # Phase 3: synthetic memory/index/retrieval tests use a fake local embedder.
    if not run.cool_before(3):
        run.add_phase(3, "SKIPPED", run.sensor_error or "cooldown sensor failure")
        run.skip_remaining(4, run.sensor_error or "stopped because required idle cooldown was not reached")
        return 1
    started = time.monotonic()
    steps3 = [run.run_guarded(3, "memory-synthetic-tests", [sys.executable, "-m", "unittest", "discover", "-s", "memory/tests", "-t", "."])]
    run.add_phase(3, "SKIPPED" if steps3[0]["status"] == "PASS" else steps3[0]["status"],
                  "synthetic memory checks passed; the 10-question NPU exit still needs local models/data.", steps3, started)
    if run.thermal_abort:
        run.add_phase(4, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2

    # Phase 4: regression only; mock mode captures payloads and performs no cloud call.
    if not run.cool_before(4):
        run.add_phase(4, "SKIPPED", run.sensor_error or "cooldown sensor failure")
        run.skip_remaining(5, run.sensor_error or "stopped because required idle cooldown was not reached")
        return 1
    started = time.monotonic()
    eval_out = run.root / "phase-4" / "mock-eval.json"
    steps4 = [run.run_guarded(4, "gate-tests", [sys.executable, "-m", "unittest", "discover", "-s", "gate/tests", "-t", "."]),
              run.run_guarded(4, "mock-synthetic-eval", [sys.executable, "-m", "eval.run_eval", "--mode", "mock",
                                  "--denylist", "eval/data/denylist.synthetic.txt", "--out", str(eval_out)])]
    status4 = "SKIPPED" if all(s["status"] == "PASS" for s in steps4) else "FAIL"
    run.add_phase(4, status4, "synthetic mock evaluation only; live 50-query run requires user data and local brain/mod endpoints.", steps4, started)
    if run.thermal_abort:
        run.add_phase(5, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2

    # Phase 5: synthetic vector generation and dry-run command inspection only.
    if not run.cool_before(5):
        run.add_phase(5, "SKIPPED", run.sensor_error or "cooldown sensor failure")
        run.skip_remaining(6, run.sensor_error or "stopped because required idle cooldown was not reached")
        return 1
    started = time.monotonic()
    pair_dir = run.root / "synthetic-cvector-pairs"
    steps5 = [run.run_guarded(5, "cvector-tests", [sys.executable, "-m", "unittest", "discover", "-s", "cvector/tests", "-t", "."]),
              run.run_guarded(5, "generate-synthetic-pairs", [sys.executable, "-m", "cvector.pairs", "--output-dir", str(pair_dir), "--count", "120", "--seed", "0"]),
              run.run_guarded(5, "cvector-generator-dry-run", ["bash", "cvector/make_cvector.sh"]),
              run.run_guarded(5, "cvector-scale-sweep-dry-run", ["bash", "cvector/scale_sweep.sh", "--dry-run", "--denylist", "eval/data/denylist.synthetic.txt", "--queries", "eval/data/queries.jsonl", "--out-dir", str(run.root / "scale-sweep")])]
    if not shutil.which("llama-cvector-generator") and not shutil.which("cvector-generator"):
        steps5.append(run.skip(5, "cvector generator binary missing; no vector model workload executed.",
                               "bash cvector/make_cvector.sh --model models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --output cvector/data/direction.gguf --execute"))
    status5 = "SKIPPED" if all(s["status"] == "PASS" for s in steps5) else "FAIL"
    run.add_phase(5, status5, "synthetic checks/dry runs only; model-backed scale eval and bake-in were not run.", steps5, started)
    if run.thermal_abort:
        run.add_phase(6, "SKIPPED", "stopped after thermal abort")
        run.write_summary()
        return 2

    # Phase 6: local synthetic package tests. The one-week field exit cannot be
    # demonstrated by a single run; do not inspect the user's real audit log.
    if not run.cool_before(6):
        run.add_phase(6, "SKIPPED", run.sensor_error or "cooldown sensor failure")
        run.write_summary()
        return 1
    started = time.monotonic()
    steps6 = [run.run_guarded(6, "hands-tests", [sys.executable, "-m", "unittest", "discover", "-s", "hands/tests", "-t", "."]),
              run.skip(6, "one-week daily-use exit requires the user's real local workflow and audit review; not run against real data.")]
    status6 = "SKIPPED" if any(s["status"] == "SKIPPED" for s in steps6) else "PASS"
    run.add_phase(6, status6, "synthetic hands checks are separate from the one-week real-use exit.", steps6, started)
    run.write_summary()
    if run.thermal_abort:
        return 2
    return 1 if any(p["status"] == "FAIL" for p in run.phases) else 0


if __name__ == "__main__":
    raise SystemExit(main())
