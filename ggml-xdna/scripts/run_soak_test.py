#!/usr/bin/env python3
"""M5 `G-SOAK` soak & fault-recovery harness for ggml-xdna.

    plan:   plan_ggml_xdna.md  (R-3, R-9, M5 `G-SOAK`)
    review: drafts/carbon_reviews_opus.md  2.1 (Unevictable pinning), 4.2 (G-SOAK)

`G-SOAK` is an 8-hour `llama-server`-class soak with 3 injected FIFO/timeout
hangs. Each hang must be recovered by `run.abort()` -> `xrt::hw_context` reset ->
HAX CPU recompute -> 3-strike unhealthy latch, with **0** crashes and a flat
`/proc/meminfo` `Unevictable`/`Mlocked`.

This harness exercises the same recovery path through the cheap harness
binaries so a soak can run unattended:

    test_weights_usage    G-WHARN / G-DEV / foreign-weight / R-9 fault latch
    test-backend-ops      per-op numerical validation (`-b XDNA0 -o MUL_MAT`)
    llama-cli             optional end-to-end generation smoke

Fault runs set `GGML_XDNA_INJECT_FAULT=1`, which makes the plugin take the
timeout/abort branch on every dispatch (R-9 test hook in xdna_common.hpp).
Because the NPU pins BO pages as `Unevictable`/`Mlocked`, a leak shows up as a
monotonic rise in those counters rather than in `MemAvailable` alone.

Stdlib only. `--dry-run` prints and validates the iteration schedule without
launching anything (and needs no binaries on disk).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import run_stock_baselines as baselines  # noqa: E402

SCHEMA = "ggml-xdna/soak-test/v1"

GGML_XDNA_BUILD = os.path.normpath(os.path.join(SCRIPT_DIR, os.pardir, "build"))
DEFAULT_TEST_WEIGHTS = os.path.join(GGML_XDNA_BUILD, "test_weights_usage")
DEFAULT_TEST_BACKEND_OPS = os.path.expanduser("~/llama.cpp/build/bin/test-backend-ops")
DEFAULT_LLAMA_CLI = os.path.expanduser("~/llama.cpp/build/bin/llama-cli")
DEFAULT_DEVICE = "XDNA0"

DEFAULT_ITERATIONS = 100
DEFAULT_DURATION_SEC = 0.0     # 0 means "iterate --iterations, ignore the clock"
DEFAULT_INJECT_FAULTS = 3      # plan M5: 3 injected hangs per soak

# A soak passes when no run crashes and pinned memory stays inside this band of
# the first measured sample. 5% of Unevictable growth is well above test noise
# yet far below a per-iteration BO leak.
LEAK_GROWTH_TOLERANCE = 0.05
LEAK_ABSOLUTE_SLACK_BYTES = 64 * 1024 * 1024


class SoakPlanError(ValueError):
    """The requested soak schedule is not runnable."""


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------
def build_schedule(iterations: int, inject_faults: int,
                   cases: tuple[str, ...] = ("weights", "backend-ops")) -> list[dict]:
    """Builds the deterministic iteration schedule.

    Fault runs are spread evenly so recovery is exercised throughout the soak
    rather than in one burst at the start, which is what makes a leak or a
    stuck unhealthy latch visible against the healthy iterations around it.
    """
    if iterations <= 0:
        raise SoakPlanError("iterations must be > 0")
    if inject_faults < 0:
        raise SoakPlanError("inject_faults must be >= 0")
    if inject_faults > iterations:
        raise SoakPlanError(
            f"cannot inject {inject_faults} faults into {iterations} iterations"
        )
    if not cases:
        raise SoakPlanError("at least one case is required")

    fault_positions: set[int] = set()
    if inject_faults:
        step = max(1, iterations // inject_faults)
        offset = step // 2
        for index in range(inject_faults):
            position = offset + index * step
            while position in fault_positions:
                position += 1
            if position >= iterations:
                position = iterations - 1
                while position in fault_positions and position > 0:
                    position -= 1
            fault_positions.add(position)
        # Clamp: if spacing pushed positions together, fill remaining slots.
        fill = 0
        while len(fault_positions) < inject_faults:
            while fill in fault_positions:
                fill += 1
            if fill >= iterations:
                raise SoakPlanError("could not place all fault runs")
            fault_positions.add(fill)

    schedule: list[dict] = []
    for index in range(iterations):
        case = cases[index % len(cases)]
        is_fault = index in fault_positions
        schedule.append({
            "iteration": index,
            "case": case,
            "expect_fault_injection": is_fault,
            "env": {"GGML_XDNA_INJECT_FAULT": "1"} if is_fault else {},
        })
    return schedule


def build_plan(cases: tuple[str, ...],
               iterations: int,
               duration_sec: float,
               inject_faults: int,
               device: str = DEFAULT_DEVICE,
               plugin: str | None = None,
               test_weights: str = DEFAULT_TEST_WEIGHTS,
               test_backend_ops: str = DEFAULT_TEST_BACKEND_OPS,
               llama_cli: str | None = None,
               model: str | None = None) -> dict:
    """Builds the soak plan: per-case argv templates plus the iteration list."""
    env_base: dict = {}
    if plugin:
        env_base["GGML_BACKEND_PATH"] = os.path.abspath(plugin)

    if cases is None or len(cases) == 0:
        cases = ("weights", "backend-ops")

    commands: dict[str, dict] = {}
    if "weights" in cases:
        commands["weights"] = {
            "description": "G-WHARN / G-DEV / R-9 fault latch harness",
            "argv": [test_weights],
            "env": dict(env_base),
        }
    if "backend-ops" in cases:
        commands["backend-ops"] = {
            "description": "per-op numerical validation on XDNA0",
            "argv": [test_backend_ops, "-b", device, "-o", "MUL_MAT"],
            "env": dict(env_base),
        }
    if "cli" in cases:
        if not llama_cli:
            raise SoakPlanError("the 'cli' case requires --llama-cli")
        if not model:
            raise SoakPlanError("the 'cli' case requires -m/--model")
        commands["cli"] = {
            "description": "end-to-end generation smoke (llama-server class load)",
            "argv": [llama_cli, "-m", model, "-ngl", "0", "-p", "soak", "-n", "8", "-st"],
            "env": dict(env_base),
        }

    missing = [name for name in cases if name not in commands]
    if missing:
        raise SoakPlanError(f"unknown soak case(s): {', '.join(missing)}")

    schedule = build_schedule(iterations, inject_faults, tuple(cases))

    return {
        "schema": SCHEMA,
        "dry_run": True,
        "config": {
            "cases": list(cases),
            "iterations": iterations,
            "duration_sec": duration_sec,
            "inject_faults": inject_faults,
            "device": device,
            "plugin": os.path.abspath(plugin) if plugin else None,
            "model": model,
            "leak_growth_tolerance": LEAK_GROWTH_TOLERANCE,
            "leak_absolute_slack_bytes": LEAK_ABSOLUTE_SLACK_BYTES,
        },
        "commands": commands,
        "schedule": schedule,
    }


def validate_plan(plan: dict) -> list[str]:
    problems: list[str] = []
    schedule = plan.get("schedule") or []
    commands = plan.get("commands") or {}
    if not schedule:
        problems.append("schedule is empty")
    if not commands:
        problems.append("no commands defined")

    fault_runs = [item for item in schedule if item["expect_fault_injection"]]
    expected = plan["config"]["inject_faults"]
    if len(fault_runs) != expected:
        problems.append(
            f"expected {expected} fault runs, schedule has {len(fault_runs)}"
        )
    for item in schedule:
        if item["case"] not in commands:
            problems.append(f"iteration {item['iteration']} uses unknown case {item['case']}")
        if item["expect_fault_injection"]:
            if item["env"].get("GGML_XDNA_INJECT_FAULT") != "1":
                problems.append(
                    f"fault iteration {item['iteration']} lacks GGML_XDNA_INJECT_FAULT=1"
                )
        elif "GGML_XDNA_INJECT_FAULT" in item["env"]:
            problems.append(f"clean iteration {item['iteration']} sets GGML_XDNA_INJECT_FAULT")

    for name, command in commands.items():
        if not command.get("argv"):
            problems.append(f"case {name} has an empty argv")
    return problems


# ---------------------------------------------------------------------------
# Leak detection
# ---------------------------------------------------------------------------
def _pinned_bytes(sample: dict) -> int | None:
    """Unevictable + Mlocked: the pages the NPU ubuf pinning keeps unswappable."""
    meminfo = (sample or {}).get("meminfo") or {}
    unevictable = meminfo.get("Unevictable")
    mlocked = meminfo.get("Mlocked")
    if unevictable is None and mlocked is None:
        return None
    return (unevictable or 0) + (mlocked or 0)


def detect_leak(samples: list[dict],
                tolerance: float = LEAK_GROWTH_TOLERANCE,
                slack_bytes: int = LEAK_ABSOLUTE_SLACK_BYTES) -> dict:
    """Judges whether a soak leaked pinned memory.

    The reference is the *first* live sample (before the first iteration). A
    leak means the pinned counter climbed past both `tolerance` (relative) and
    `slack_bytes` (absolute floor) above that baseline. GTT is checked the same
    way, since a leaked BO also shows up there on Vulkan-attached runs.
    """
    live = [s for s in samples if s]
    if len(live) < 2:
        return {
            "evaluated": False, "ok": True,
            "reason": "fewer than two memory samples; leak verdict unavailable",
            "samples": len(live),
        }

    pinned_values = [v for v in (_pinned_bytes(s) for s in live) if v is not None]
    gtt_values = [s.get("gtt_used") for s in live if s.get("gtt_used") is not None]

    result: dict = {"evaluated": True, "ok": True, "samples": len(live)}

    if len(pinned_values) >= 2:
        first, last = pinned_values[0], pinned_values[-1]
        peak = max(pinned_values)
        drift = last - first
        peak_drift = peak - first
        allowed = max(int(first * tolerance), slack_bytes)
        ok = peak_drift <= allowed
        result["pinned"] = {
            "first": first, "last": last, "peak": peak,
            "drift": drift, "peak_drift": peak_drift,
            "allowed": allowed, "ok": ok,
            "series": pinned_values,
        }
        result["ok"] = result["ok"] and ok
    else:
        result["pinned"] = {"evaluated": False, "reason": "Unevictable/Mlocked unavailable"}

    if len(gtt_values) >= 2:
        first, last = gtt_values[0], gtt_values[-1]
        peak = max(gtt_values)
        drift = last - first
        peak_drift = peak - first
        allowed = max(int(first * tolerance), slack_bytes)
        ok = peak_drift <= allowed
        result["gtt"] = {
            "first": first, "last": last, "peak": peak,
            "drift": drift, "peak_drift": peak_drift,
            "allowed": allowed, "ok": ok,
        }
        result["ok"] = result["ok"] and ok
    else:
        result["gtt"] = {"evaluated": False, "reason": "mem_info_gtt_used unavailable"}

    return result


def evaluate_soak(results: list[dict], samples: list[dict]) -> dict:
    """G-SOAK: zero crashes, every fault recovered, bounded memory drift."""
    crashes = [r for r in results if r.get("status") != "ok"]
    fault_runs = [r for r in results if r.get("expect_fault_injection")]
    clean_runs = [r for r in results if not r.get("expect_fault_injection")]

    fault_recovered = all(r.get("status") == "ok" for r in fault_runs)
    leak = detect_leak(samples)

    return {
        "gate": "G-SOAK",
        "description": "zero crashes, fault injection recovers, pinned memory flat",
        "ok": not crashes and fault_recovered and leak["ok"],
        "iterations": len(results),
        "crashes": len(crashes),
        "crash_ids": [r.get("iteration") for r in crashes],
        "fault_runs": len(fault_runs),
        "fault_runs_recovered": sum(1 for r in fault_runs if r.get("status") == "ok"),
        "clean_runs": len(clean_runs),
        "leak": leak,
    }


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def _run_command(argv: list[str], env_extra: dict, timeout: float) -> dict:
    env = dict(os.environ)
    env.update(env_extra)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_fh, \
            tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_fh:
        try:
            completed = subprocess.run(
                argv, env=env, stdout=out_fh, stderr=err_fh,
                timeout=timeout if timeout and timeout > 0 else None, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return {"status": "error", "error": str(exc), "exit_code": None}
        out_fh.seek(0)
        err_fh.seek(0)
        stderr = err_fh.read()
    return {
        "status": "ok" if completed.returncode == 0 else "crashed",
        "exit_code": completed.returncode,
        "stderr_tail": (stderr or "")[-1000:] if completed.returncode else "",
    }


def execute_plan(plan: dict, timeout: float,
                 probe_interval: float = baselines.DEFAULT_PROBE_INTERVAL,
                 monitor_memory: bool = True) -> dict:
    """Runs the schedule, sampling memory before the first run and after each."""
    commands = plan["commands"]
    schedule = plan["schedule"]
    config = plan["config"]
    duration = float(config.get("duration_sec") or 0.0)

    monitor_enabled = monitor_memory
    samples: list[dict] = []
    if monitor_enabled:
        samples.append(baselines.sample_memory())

    results: list[dict] = []
    started = time.monotonic()
    for item in schedule:
        if duration > 0 and (time.monotonic() - started) >= duration:
            run_status = {"status": "skipped", "reason": "duration budget exhausted"}
        else:
            command = commands[item["case"]]
            env_extra = dict(command["env"])
            env_extra.update(item["env"])
            run_status = _run_command(command["argv"], env_extra, timeout)
        record = {
            "iteration": item["iteration"],
            "case": item["case"],
            "expect_fault_injection": item["expect_fault_injection"],
            **run_status,
        }
        results.append(record)
        if monitor_enabled:
            samples.append(baselines.sample_memory())

    executed = [r for r in results if r.get("status") != "skipped"]
    gate = evaluate_soak(executed, samples)
    return {"results": results, "samples": samples, "gates": {"G-SOAK": gate}}


def compute_overall_ok(results: list[dict], gates: dict) -> bool:
    if not results:
        return False
    if any(r.get("status") in ("crashed", "error") for r in results):
        return False
    if not gates:
        return False
    return all(gate.get("ok", False) for gate in gates.values())


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------
def render_markdown(report: dict) -> str:
    lines = ["# ggml-xdna `G-SOAK` report", ""]
    config = report.get("config", {})
    lines += [
        f"- iterations: {config.get('iterations')}",
        f"- duration budget: {config.get('duration_sec')} s",
        f"- injected faults: {config.get('inject_faults')}",
        f"- cases: {', '.join(config.get('cases') or [])}",
        "",
    ]
    gate = report.get("gates", {}).get("G-SOAK")
    if gate:
        leak = gate.get("leak", {})
        pinned = leak.get("pinned", {})
        gtt = leak.get("gtt", {})
        lines += [
            f"## verdict: {'PASS' if gate.get('ok') else 'FAIL'}",
            "",
            "| metric | value |",
            "|---|---|",
            f"| iterations run | {gate.get('iterations')} |",
            f"| crashes | {gate.get('crashes')} |",
            f"| fault runs recovered | {gate.get('fault_runs_recovered')}/{gate.get('fault_runs')} |",
            f"| pinned peak drift (B) | {pinned.get('peak_drift', 'n/a')} |",
            f"| pinned allowed (B) | {pinned.get('allowed', 'n/a')} |",
            f"| GTT peak drift (B) | {gtt.get('peak_drift', 'n/a')} |",
            f"| GTT allowed (B) | {gtt.get('allowed', 'n/a')} |",
        ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_soak_test.py",
        description="Run/validate the M5 G-SOAK soak & fault-recovery harness (ggml-xdna).",
    )
    parser.add_argument("--cases", default="weights,backend-ops",
                        help="comma-separated cases: weights, backend-ops, cli")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS)
    parser.add_argument("--duration-sec", type=float, default=DEFAULT_DURATION_SEC,
                        help="wall-clock budget in seconds; 0 means run all iterations")
    parser.add_argument("--inject-faults", type=int, default=DEFAULT_INJECT_FAULTS,
                        help="number of GGML_XDNA_INJECT_FAULT=1 runs (default: 3)")
    parser.add_argument("--device", default=DEFAULT_DEVICE)
    parser.add_argument("--plugin", default=None,
                        help="GGML_BACKEND_PATH for every run")
    parser.add_argument("--test-weights", default=DEFAULT_TEST_WEIGHTS)
    parser.add_argument("--test-backend-ops", default=DEFAULT_TEST_BACKEND_OPS)
    parser.add_argument("--llama-cli", default=None)
    parser.add_argument("-m", "--model", default=None)
    parser.add_argument("--timeout", type=float, default=900.0,
                        help="per-iteration timeout in seconds (default: 900)")
    parser.add_argument("--probe-interval", type=float,
                        default=baselines.DEFAULT_PROBE_INTERVAL)
    parser.add_argument("--no-memory-probe", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="print and validate the schedule without running anything")
    parser.add_argument("--json", action="store_true",
                        help="emit the JSON report on stdout (default: JSON + Markdown files only)")
    parser.add_argument("--out", default=None, help="write the JSON report to this path")
    parser.add_argument("--markdown-out", default=None, help="write the Markdown report to this path")
    return parser


def _split_cases(text: str) -> tuple[str, ...]:
    cases = tuple(part.strip() for part in (text or "").split(",") if part.strip())
    if not cases:
        raise SoakPlanError("--cases must name at least one case")
    return cases


def _emit(report: dict, args: argparse.Namespace) -> None:
    payload = json.dumps(report, indent=2)
    if args.out:
        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        print(f"wrote {out_path}", file=sys.stderr)
    if args.markdown_out:
        md_path = os.path.abspath(args.markdown_out)
        os.makedirs(os.path.dirname(md_path) or ".", exist_ok=True)
        with open(md_path, "w", encoding="utf-8") as handle:
            handle.write(render_markdown(report))
        print(f"wrote {md_path}", file=sys.stderr)
    if args.json or not (args.out or args.markdown_out):
        print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        cases = _split_cases(args.cases)
        plan = build_plan(
            cases=cases,
            iterations=args.iterations,
            duration_sec=args.duration_sec,
            inject_faults=args.inject_faults,
            device=args.device,
            plugin=args.plugin,
            test_weights=args.test_weights,
            test_backend_ops=args.test_backend_ops,
            llama_cli=args.llama_cli,
            model=args.model,
        )
    except SoakPlanError as exc:
        parser.error(str(exc))

    problems = validate_plan(plan)
    plan["validation"] = {"ok": not problems, "problems": problems}

    if args.dry_run:
        plan["memory_probe"] = {
            "enabled": not args.no_memory_probe,
            "gtt_used": baselines.read_gtt_used(),
            "meminfo": baselines.read_meminfo(),
        }
        _emit(plan, args)
        return 0 if not problems else 1

    if problems:
        for problem in problems:
            print(f"plan validation failed: {problem}", file=sys.stderr)
        return 1

    # Live runs need the binaries they will execute.
    missing: list[str] = []
    for name, command in plan["commands"].items():
        binary = command["argv"][0]
        if not (os.access(binary, os.X_OK) or shutil.which(binary)):
            missing.append(f"{name}: {binary}")
    if missing:
        for item in missing:
            print(f"soak binary not executable: {item}", file=sys.stderr)
        print("use --dry-run to validate the schedule without the binaries", file=sys.stderr)
        return 1

    report = dict(plan)
    report["dry_run"] = False
    executed = execute_plan(
        plan, args.timeout,
        probe_interval=args.probe_interval,
        monitor_memory=not args.no_memory_probe,
    )
    report.update(executed)
    report["ok"] = compute_overall_ok(report["results"], report["gates"])
    _emit(report, args)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
