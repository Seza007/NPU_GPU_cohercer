#!/usr/bin/env python3
"""M0 stock-baseline matrix runner for ggml-xdna.

    plan:   plan_ggml_xdna.md  (R-10, gates G-E2E / G-DEV)
    review: drafts/opus_reviews_carbon.md  2.B.1 (stock baseline is mislabelled)

The three mandatory stock baselines are the Vulkan op-offload reference the NPU
has to beat. They are produced by the untouched ~/llama.cpp build:

    i-default            -ngl <ngl>                             (Vulkan_Host + op-offload)
    i-no-host            -ngl <ngl> --no-host                   (CPU_REPACK, CPU prefill, repacked decode)
    i-no-host-no-repack  -ngl <ngl> --no-host --no-repack       (CPU buffer + op-offload)

With --plugin <libggml-xdna.so> two extra rows are planned:

    iv-plugin-inert      GGML_BACKEND_PATH=<plugin>             (G-DEV: must match i-default within +-2%)
    v-mode2a-accel       GGML_BACKEND_PATH=<plugin> GGML_XDNA_MODE=accel   (G-E2E)

Stdlib only. `--dry-run` prints the plan and never launches llama-bench.

Memory accounting (review 3.4, plan 4.5): every row samples
`/sys/class/drm/card1/device/mem_info_gtt_used` (Vulkan/amdgpu GTT bytes) and
`/proc/meminfo` (`MemTotal`, `MemAvailable`, `Unevictable`, `Mlocked`) once before
launch and then on a timer, and reports before/peak/after plus the peak delta.
G-E2E additionally requires Mode 2a's peak GTT delta to be no worse than
i-default's, turning the documented TTM-bypass saving into a checked gate.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA = "ggml-xdna/stock-baselines/v1"

DEFAULT_LLAMA_BENCH = os.path.expanduser("~/llama.cpp/build/bin/llama-bench")
DEFAULT_NGL = 20
DEFAULT_PROMPT_SIZES = "512,2048"
DEFAULT_GEN_SIZES = "128"

# G-MEM / G-E2E memory accounting (plan 4.5, review 3.4): XDNA_Host pierces the
# amdgpu TTM cap, so Vulkan GTT pressure must be reported alongside t/s.
DEFAULT_GTT_USED_PATH = "/sys/class/drm/card1/device/mem_info_gtt_used"
DEFAULT_MEMINFO_PATH = "/proc/meminfo"
MEMINFO_KEYS = ("MemTotal", "MemAvailable", "Unevictable", "Mlocked")
DEFAULT_PROBE_INTERVAL = 0.25
# G-E2E: Mode 2a must additionally show a *lower* peak GTT delta than i-default.
GATE_E2E_GTT_MUST_DROP = True

BASELINE_DEFAULT = "i-default"
BASELINE_NO_HOST = "i-no-host"
BASELINE_NO_HOST_NO_REPACK = "i-no-host-no-repack"
BASELINE_PLUGIN_INERT = "iv-plugin-inert"
BASELINE_MODE2A = "v-mode2a-accel"

# G-DEV: plugin-inert must reproduce the stock default within this relative band.
GATE_DEV_TOLERANCE = 0.02
# G-E2E: decode (M=1) must not regress against stock beyond this relative band.
GATE_E2E_MAX_DECODE_REGRESSION = 0.02

# llama-bench dialects.
#   spec   - flag spellings as written in plan_ggml_xdna.md / R-6.
#   pinned - the local ece963f41b0b build: --no-host takes an explicit 0|1 and
#            exposes no repack toggle (use_extra_bufts defaults true).
DIALECT_SPEC = "spec"
DIALECT_PINNED = "pinned"


class BenchParseError(ValueError):
    """llama-bench JSON could not be parsed into the expected shape."""


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def _csv_ints(text: str) -> list[int]:
    out: list[int] = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        value = int(part)
        if value < 0:
            raise ValueError(f"size must be >= 0, got {value}")
        out.append(value)
    if not out:
        raise ValueError("at least one size is required")
    return out


def _bench_argv(llama_bench: str, model: str, ngl: int, extra: list[str],
                prompt_sizes: list[int], gen_sizes: list[int]) -> list[str]:
    return [
        llama_bench,
        "-m", model,
        "-ngl", str(ngl),
        *extra,
        "-p", ",".join(str(v) for v in prompt_sizes),
        "-n", ",".join(str(v) for v in gen_sizes),
        "-o", "json",
    ]


def _host_flags(dialect: str, no_repack: bool) -> tuple[list[str], list[str]]:
    """Returns (argv fragments, notes) for --no-host / --no-repack in a dialect."""
    notes: list[str] = []
    if dialect == DIALECT_PINNED:
        flags = ["--no-host", "1"]
        if no_repack:
            notes.append(
                "pinned llama-bench has no repack toggle; --no-repack omitted. "
                "Repack stays enabled (use_extra_bufts defaults true), so this row "
                "is NOT the documented i-no-host-no-repack configuration."
            )
    else:
        flags = ["--no-host"]
        if no_repack:
            flags = ["--no-host", "--no-repack"]
    return flags, notes


def build_plan(model: str | None, llama_bench: str, ngl: int,
               prompt_sizes: list[int], gen_sizes: list[int],
               plugin: str | None, dialect: str = DIALECT_SPEC,
               gtt_path: str = DEFAULT_GTT_USED_PATH,
               meminfo_path: str = DEFAULT_MEMINFO_PATH,
               require_gtt_drop: bool = GATE_E2E_GTT_MUST_DROP) -> dict:
    """Builds the full baseline plan without touching the filesystem or hardware."""
    model_arg = model if model else "<model.gguf>"
    entries: list[dict] = []

    default_argv = _bench_argv(llama_bench, model_arg, ngl, [], prompt_sizes, gen_sizes)
    entries.append({
        "id": BASELINE_DEFAULT,
        "description": "stock Vulkan_Host + op-offload (no env, no extra flags)",
        "argv": default_argv,
        "env": {},
        "notes": [],
    })

    no_host_flags, no_host_notes = _host_flags(dialect, no_repack=False)
    entries.append({
        "id": BASELINE_NO_HOST,
        "description": "CPU_REPACK host layers, CPU prefill, repacked CPU decode",
        "argv": _bench_argv(llama_bench, model_arg, ngl, no_host_flags, prompt_sizes, gen_sizes),
        "env": {},
        "notes": no_host_notes,
    })

    no_host_nr_flags, no_host_nr_notes = _host_flags(dialect, no_repack=True)
    entries.append({
        "id": BASELINE_NO_HOST_NO_REPACK,
        "description": "plain CPU buffer + op-offload (no host buft, no repack)",
        "argv": _bench_argv(llama_bench, model_arg, ngl, no_host_nr_flags, prompt_sizes, gen_sizes),
        "env": {},
        "notes": no_host_nr_notes,
    })

    warnings: list[str] = []
    if entries[2]["argv"] == entries[1]["argv"]:
        warnings.append(
            f"{BASELINE_NO_HOST_NO_REPACK} collapses onto {BASELINE_NO_HOST}: this dialect "
            "cannot express the no-repack configuration, so the two rows measure the same thing"
        )
    if plugin:
        plugin_abs = os.path.abspath(plugin)
        if not os.path.isfile(plugin_abs):
            warnings.append(f"--plugin does not exist on disk: {plugin_abs}")
        entries.append({
            "id": BASELINE_PLUGIN_INERT,
            "description": "plugin loaded, GGML_XDNA_MODE unset: must be inert (G-DEV)",
            "argv": list(default_argv),
            "env": {"GGML_BACKEND_PATH": plugin_abs},
            "notes": ["argv identical to i-default; only GGML_BACKEND_PATH differs"],
        })
        entries.append({
            "id": BASELINE_MODE2A,
            "description": "plugin loaded in Mode 2a (ACCEL): NPU prefill, CPU decode (G-E2E)",
            "argv": list(default_argv),
            "env": {"GGML_BACKEND_PATH": plugin_abs, "GGML_XDNA_MODE": "accel"},
            "notes": ["never list XDNA0 in --device in ACCEL mode (R-1)"],
        })
    else:
        warnings.append("--plugin not given: iv-plugin-inert / v-mode2a-accel rows omitted (G-DEV/G-E2E unmeasurable)")

    return {
        "schema": SCHEMA,
        "dry_run": True,
        "config": {
            "model": model,
            "llama_bench": llama_bench,
            "ngl": ngl,
            "prompt_sizes": prompt_sizes,
            "gen_sizes": gen_sizes,
            "plugin": os.path.abspath(plugin) if plugin else None,
            "bench_dialect": dialect,
            "gtt_used_path": gtt_path,
            "meminfo_path": meminfo_path,
            "require_gtt_drop": require_gtt_drop,
        },
        "plan": entries,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Memory accounting probes (G-MEM / G-E2E)
# ---------------------------------------------------------------------------
# A "sample" is a plain JSON-able dict so reports stay portable:
#   {"gtt_used": int|None, "meminfo": {key: int|None}, "timestamp": float}
def read_gtt_used(path: str = DEFAULT_GTT_USED_PATH) -> int | None:
    """Reads Vulkan/amdgpu GTT bytes in use, or None when the sysfs node is absent.

    `/sys/class/drm/cardN/device/mem_info_gtt_used` is a root-readable plain
    integer on amdgpu; a missing node is normal on non-AMD hosts.
    """
    try:
        with open(path, "r", encoding="ascii") as handle:
            text = handle.read().strip()
    except OSError:
        return None
    if not text:
        return None
    try:
        return int(text, 0)
    except ValueError:
        return None


def read_meminfo(keys=MEMINFO_KEYS, path: str = DEFAULT_MEMINFO_PATH) -> dict:
    """Reads selected /proc/meminfo fields and normalises them to bytes.

    /proc/meminfo reports kB; converting to bytes keeps GTT and RAM numbers in
    one unit so leak/ceiling maths never mixes scales.
    """
    wanted = set(keys)
    out: dict = {key: None for key in keys}
    try:
        with open(path, "r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                name, _, rest = line.partition(":")
                name = name.strip()
                if name not in wanted:
                    continue
                parts = rest.split()
                if not parts:
                    continue
                try:
                    value = int(parts[0])
                except ValueError:
                    continue
                unit = parts[1].lower() if len(parts) > 1 else ""
                out[name] = value * 1024 if unit == "kb" else value
    except OSError:
        pass
    return out


def sample_memory(gtt_path: str = DEFAULT_GTT_USED_PATH,
                  meminfo_path: str = DEFAULT_MEMINFO_PATH) -> dict:
    return {
        "timestamp": time.monotonic(),
        "gtt_used": read_gtt_used(gtt_path),
        "meminfo": read_meminfo(path=meminfo_path),
    }


def _bytes_delta(after, before):
    if after is None or before is None:
        return None
    return after - before


def summarise_memory_samples(before: dict, peak_samples: list[dict], after: dict) -> dict:
    """Reduces before/peak/after samples into the report's memory block.

    `delta` is peak-minus-before: the peak *growth* attributable to the run.
    `retained` is after-minus-before: bytes that never came back (leak signal).
    """
    peaks = [s for s in peak_samples if s]
    peak_gtt = None
    gtt_values = [s.get("gtt_used") for s in peaks if s.get("gtt_used") is not None]
    if gtt_values:
        peak_gtt = max(gtt_values)

    before_gtt = before.get("gtt_used") if before else None
    after_gtt = after.get("gtt_used") if after else None

    meminfo_peak: dict = {}
    before_mem = (before or {}).get("meminfo") or {}
    after_mem = (after or {}).get("meminfo") or {}
    peak_mem: dict = {}
    for sample in peaks:
        for key, value in (sample.get("meminfo") or {}).items():
            if value is None:
                continue
            if peak_mem.get(key) is None:
                peak_mem[key] = value
            elif key == "MemAvailable":
                peak_mem[key] = min(peak_mem[key], value)
            else:
                peak_mem[key] = max(peak_mem[key], value)

    for key in MEMINFO_KEYS:
        b = before_mem.get(key)
        a = after_mem.get(key)
        p = peak_mem.get(key)
        meminfo_peak[key] = {
            "before": b,
            "peak": p,
            "after": a,
            "delta": _bytes_delta(p, b),
            "retained": _bytes_delta(a, b),
        }

    return {
        "gtt_used": {
            "before": before_gtt,
            "peak": peak_gtt,
            "after": after_gtt,
            "delta": _bytes_delta(peak_gtt, before_gtt),
            "retained": _bytes_delta(after_gtt, before_gtt),
        },
        "meminfo": meminfo_peak,
        "samples": len(peaks),
    }


def summarise_memory_series(samples: list[dict]) -> dict:
    """before = first live sample, after = last live sample, peak = max over all."""
    live = [s for s in samples if s]
    if not live:
        return summarise_memory_samples({}, [], {})
    return summarise_memory_samples(live[0], live[1:-1] or [], live[-1])


class MemoryMonitor:
    """Samples GTT + /proc/meminfo around a subprocess (best-effort, never fatal)."""

    def __init__(self, gtt_path: str = DEFAULT_GTT_USED_PATH,
                 meminfo_path: str = DEFAULT_MEMINFO_PATH,
                 interval: float = DEFAULT_PROBE_INTERVAL, enabled: bool = True):
        self.gtt_path = gtt_path
        self.meminfo_path = meminfo_path
        self.interval = interval
        self.enabled = enabled
        self.samples: list[dict] = []

    def __enter__(self):
        if self.enabled:
            self.samples.append(self._sample())
        return self

    def poll(self):
        if self.enabled:
            self.samples.append(self._sample())

    def _sample(self) -> dict:
        return sample_memory(self.gtt_path, self.meminfo_path)

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            self.samples.append(self._sample())
        return False

    def summary(self) -> dict:
        return summarise_memory_series(self.samples)


# ---------------------------------------------------------------------------
# llama-bench JSON parsing
# ---------------------------------------------------------------------------
def _strip_to_array(text: str) -> str:
    """llama-bench may emit backend chatter around the JSON array; isolate it.

    The json printer opens with a line containing `[` alone and closes with `]`
    alone, so anchor on those line boundaries instead of the first bracket seen.
    """
    start = -1
    for match in re.finditer(r"(?m)^[ \t]*\[[ \t]*$", text):
        start = match.start() + match.group(0).index("[")
        break
    if start == -1:
        # Single-line array, or chatter without a clean opening line.
        start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise BenchParseError("no JSON array found in llama-bench output")
    return text[start:end + 1]


def _as_float(value, field: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise BenchParseError(f"field {field!r} is not a number: {value!r}") from exc


def _as_int(value, field: str) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError) as exc:
        raise BenchParseError(f"field {field!r} is not an integer: {value!r}") from exc


def _shape_label(n_prompt: int, n_gen: int) -> str:
    if n_prompt and n_gen:
        return f"pp{n_prompt}+tg{n_gen}"
    if n_prompt:
        return f"pp{n_prompt}"
    if n_gen:
        return f"tg{n_gen}"
    return "idle"


def parse_llama_bench_json(raw_stdout: str) -> list[dict]:
    """Parses `llama-bench -o json` stdout into normalised rows.

    Each row carries avg_ts, stddev_ts, n_prompt, n_gen and backends, plus a
    derived `shape` label and `backends_list`.
    """
    if not isinstance(raw_stdout, str) or not raw_stdout.strip():
        raise BenchParseError("empty llama-bench output")

    payload = _strip_to_array(raw_stdout)
    try:
        data = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise BenchParseError(f"invalid llama-bench JSON: {exc}") from exc

    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise BenchParseError(f"expected a JSON array of tests, got {type(data).__name__}")

    rows: list[dict] = []
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise BenchParseError(f"test #{index} is not an object")
        for required in ("avg_ts", "stddev_ts", "n_prompt", "n_gen", "backends"):
            if required not in item:
                raise BenchParseError(f"test #{index} missing field {required!r}")
        n_prompt = _as_int(item["n_prompt"], "n_prompt")
        n_gen = _as_int(item["n_gen"], "n_gen")
        backends = item["backends"]
        if not isinstance(backends, str):
            backends = str(backends)
        row = {
            "shape": _shape_label(n_prompt, n_gen),
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "avg_ts": _as_float(item["avg_ts"], "avg_ts"),
            "stddev_ts": _as_float(item["stddev_ts"], "stddev_ts"),
            "backends": backends,
            "backends_list": [b for b in backends.split(",") if b],
        }
        for passthrough in ("avg_ns", "stddev_ns", "samples_ts", "n_gpu_layers", "model_filename"):
            if passthrough in item:
                row[passthrough] = item[passthrough]
        rows.append(row)
    if not rows:
        raise BenchParseError("llama-bench JSON array is empty")
    return rows


def index_by_shape(rows: list[dict]) -> dict[str, dict]:
    return {row["shape"]: row for row in rows}


def _rel_delta(candidate: float, baseline: float) -> float | None:
    if baseline == 0:
        return None
    return (candidate - baseline) / baseline


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def evaluate_g_dev(baseline_rows: list[dict], plugin_rows: list[dict],
                   tolerance: float = GATE_DEV_TOLERANCE) -> dict:
    """G-DEV inertness: plugin-inert t/s must match stock default within +-tolerance."""
    base = index_by_shape(baseline_rows)
    cand = index_by_shape(plugin_rows)
    compared: list[dict] = []
    missing: list[str] = []

    for shape, base_row in base.items():
        cand_row = cand.get(shape)
        if cand_row is None:
            missing.append(shape)
            continue
        delta = _rel_delta(cand_row["avg_ts"], base_row["avg_ts"])
        ok = delta is not None and abs(delta) <= tolerance
        compared.append({
            "shape": shape,
            "baseline_avg_ts": base_row["avg_ts"],
            "plugin_avg_ts": cand_row["avg_ts"],
            "rel_delta": delta,
            "ok": ok,
        })

    return {
        "gate": "G-DEV",
        "description": "plugin loaded but inert: must match i-default within tolerance",
        "tolerance": tolerance,
        "ok": bool(compared) and not missing and all(r["ok"] for r in compared),
        "rows": compared,
        "missing_shapes": missing,
    }


def evaluate_g_e2e(baseline_rows: list[dict], mode2a_rows: list[dict],
                   max_decode_regression: float = GATE_E2E_MAX_DECODE_REGRESSION,
                   baseline_memory: dict | None = None,
                   mode2a_memory: dict | None = None,
                   require_gtt_drop: bool = GATE_E2E_GTT_MUST_DROP) -> dict:
    """G-E2E: Mode 2a prefill must beat stock, decode must not regress.

    When both memory blocks are supplied, the reported `mem_info_gtt_used` peak
    delta must not exceed the stock default's (review 3.4: document the GTT
    savings, not just the throughput delta).
    """
    base = index_by_shape(baseline_rows)
    cand = index_by_shape(mode2a_rows)
    compared: list[dict] = []
    missing: list[str] = []

    for shape, base_row in base.items():
        cand_row = cand.get(shape)
        if cand_row is None:
            missing.append(shape)
            continue
        base_ts = base_row["avg_ts"]
        is_decode = base_row["n_prompt"] == 0 and base_row["n_gen"] > 0
        speedup = (cand_row["avg_ts"] / base_ts) if base_ts else None
        if speedup is None:
            ok = False
        elif is_decode:
            ok = speedup >= (1.0 - max_decode_regression)
        else:
            ok = speedup >= 1.0
        compared.append({
            "shape": shape,
            "phase": "decode" if is_decode else "prefill",
            "baseline_avg_ts": base_ts,
            "mode2a_avg_ts": cand_row["avg_ts"],
            "speedup": speedup,
            "ok": ok,
        })

    memory = _compare_gtt(baseline_memory, mode2a_memory, require_gtt_drop)
    speed_ok = bool(compared) and not missing and all(r["ok"] for r in compared)
    memory_ok = memory["ok"] if memory["evaluated"] else True

    return {
        "gate": "G-E2E",
        "description": "Mode 2a speedup over stock default; decode regression bounded; GTT delta not worse",
        "max_decode_regression": max_decode_regression,
        "ok": speed_ok and memory_ok,
        "rows": compared,
        "missing_shapes": missing,
        "memory": memory,
    }


def _gtt_delta(memory: dict | None):
    if not isinstance(memory, dict):
        return None
    gtt = memory.get("gtt_used") or {}
    delta = gtt.get("delta")
    if delta is None:
        delta = gtt.get("retained")
    return delta


def _compare_gtt(baseline_memory: dict | None, mode2a_memory: dict | None,
                 require_gtt_drop: bool) -> dict:
    """Peak GTT growth for Mode 2a must be <= the stock baseline's."""
    base_delta = _gtt_delta(baseline_memory)
    cand_delta = _gtt_delta(mode2a_memory)
    if base_delta is None or cand_delta is None:
        return {
            "evaluated": False,
            "ok": True,
            "required": require_gtt_drop,
            "reason": "mem_info_gtt_used unavailable; GTT comparison skipped",
            "baseline_delta": base_delta,
            "mode2a_delta": cand_delta,
        }
    ok = (cand_delta <= base_delta) if require_gtt_drop else True
    return {
        "evaluated": True,
        "ok": ok,
        "required": require_gtt_drop,
        "baseline_delta": base_delta,
        "mode2a_delta": cand_delta,
        "saved_bytes": base_delta - cand_delta,
    }


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def _run_baseline(entry: dict, timeout: float,
                  gtt_path: str = DEFAULT_GTT_USED_PATH,
                  meminfo_path: str = DEFAULT_MEMINFO_PATH,
                  probe_interval: float = DEFAULT_PROBE_INTERVAL,
                  monitor_memory: bool = True) -> dict:
    """Runs one baseline, sampling GTT/meminfo while it executes.

    Sampling is best-effort: a missing sysfs node yields `null` fields, never an
    error, so the report stays usable on non-AMD hosts.
    """
    argv = entry["argv"]
    env = dict(os.environ)
    env.update(entry["env"])
    monitor = MemoryMonitor(gtt_path=gtt_path, meminfo_path=meminfo_path,
                            interval=probe_interval, enabled=monitor_memory)
    # Temp files (not pipes) so a chatty llama-bench can never deadlock the poll loop.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_fh, \
            tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_fh:
        try:
            with monitor:
                process = subprocess.Popen(argv, env=env, stdout=out_fh, stderr=err_fh, text=True)
                deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
                timed_out = False
                while process.poll() is None:
                    if deadline is not None and time.monotonic() >= deadline:
                        process.kill()
                        process.wait()
                        timed_out = True
                        break
                    monitor.poll()
                    time.sleep(max(probe_interval, 0.01))
                returncode = process.returncode
        except OSError as exc:
            return {"id": entry["id"], "status": "error", "error": str(exc), "argv": argv,
                    "memory": monitor.summary()}
        except subprocess.SubprocessError as exc:
            return {"id": entry["id"], "status": "error", "error": str(exc), "argv": argv,
                    "memory": monitor.summary()}

        memory = monitor.summary()
        out_fh.seek(0)
        err_fh.seek(0)
        stdout = out_fh.read()
        stderr = err_fh.read()

    if timed_out:
        return {"id": entry["id"], "status": "timeout", "argv": argv, "memory": memory,
                "stderr_tail": (stderr or "")[-2000:]}
    if returncode != 0:
        return {
            "id": entry["id"],
            "status": "failed",
            "returncode": returncode,
            "argv": argv,
            "stderr_tail": (stderr or "")[-2000:],
            "memory": memory,
        }
    try:
        rows = parse_llama_bench_json(stdout)
    except BenchParseError as exc:
        return {
            "id": entry["id"],
            "status": "parse_error",
            "error": str(exc),
            "argv": argv,
            "stderr_tail": (stderr or "")[-2000:],
            "memory": memory,
        }
    return {"id": entry["id"], "status": "ok", "argv": argv, "rows": rows, "memory": memory}


def compute_overall_ok(results: dict, gates: dict) -> bool:
    """A run succeeds only if every row executed and every evaluated gate passed."""
    if not results:
        return False
    if any(row.get("status") != "ok" for row in results.values()):
        return False
    return all(gate.get("ok", False) for gate in gates.values())


def execute_plan(plan: dict, timeout: float,
                 gtt_path: str = DEFAULT_GTT_USED_PATH,
                 meminfo_path: str = DEFAULT_MEMINFO_PATH,
                 probe_interval: float = DEFAULT_PROBE_INTERVAL,
                 monitor_memory: bool = True) -> dict:
    results: dict[str, dict] = {}
    for entry in plan["plan"]:
        results[entry["id"]] = _run_baseline(
            entry, timeout,
            gtt_path=gtt_path, meminfo_path=meminfo_path,
            probe_interval=probe_interval, monitor_memory=monitor_memory,
        )

    gates: dict[str, dict] = {}
    default = results.get(BASELINE_DEFAULT, {})
    if default.get("status") == "ok":
        inert = results.get(BASELINE_PLUGIN_INERT, {})
        if inert.get("status") == "ok":
            gates["G-DEV"] = evaluate_g_dev(default["rows"], inert["rows"])
        accel = results.get(BASELINE_MODE2A, {})
        if accel.get("status") == "ok":
            gates["G-E2E"] = evaluate_g_e2e(
                default["rows"], accel["rows"],
                baseline_memory=default.get("memory"),
                mode2a_memory=accel.get("memory"),
                require_gtt_drop=bool(plan.get("config", {}).get("require_gtt_drop", GATE_E2E_GTT_MUST_DROP)),
            )

    memory = {row_id: result.get("memory") for row_id, result in results.items()}
    return {"results": results, "gates": gates, "memory": memory}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_stock_baselines.py",
        description="Run the M0 stock llama.cpp baseline matrix (ggml-xdna R-10).",
    )
    parser.add_argument("--model", default=None, help="path to a .gguf model (required unless --dry-run)")
    parser.add_argument("--llama-bench", default=DEFAULT_LLAMA_BENCH,
                        help=f"path to llama-bench (default: {DEFAULT_LLAMA_BENCH})")
    parser.add_argument("--ngl", type=int, default=DEFAULT_NGL,
                        help=f"GPU layers for every row (default: {DEFAULT_NGL})")
    parser.add_argument("--prompt-sizes", default=DEFAULT_PROMPT_SIZES,
                        help=f"comma-separated prefill sizes (default: {DEFAULT_PROMPT_SIZES})")
    parser.add_argument("--gen-sizes", default=DEFAULT_GEN_SIZES,
                        help=f"comma-separated decode sizes (default: {DEFAULT_GEN_SIZES})")
    parser.add_argument("--plugin", default=None,
                        help="path to libggml-xdna.so; adds iv-plugin-inert and v-mode2a-accel")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the JSON plan without launching llama-bench")
    parser.add_argument("--out", default=None, help="write the JSON report to this path")
    parser.add_argument("--bench-dialect", choices=(DIALECT_SPEC, DIALECT_PINNED),
                        default=DIALECT_SPEC,
                        help="flag dialect: 'spec' (plan text) or 'pinned' (local ece963f build)")
    parser.add_argument("--timeout", type=float, default=1800.0,
                        help="per-baseline timeout in seconds (default: 1800)")
    parser.add_argument("--gtt-used-path", default=DEFAULT_GTT_USED_PATH,
                        help=f"mem_info_gtt_used sysfs node (default: {DEFAULT_GTT_USED_PATH})")
    parser.add_argument("--meminfo-path", default=DEFAULT_MEMINFO_PATH,
                        help=f"/proc/meminfo path (default: {DEFAULT_MEMINFO_PATH})")
    parser.add_argument("--probe-interval", type=float, default=DEFAULT_PROBE_INTERVAL,
                        help=f"memory sampling interval in seconds (default: {DEFAULT_PROBE_INTERVAL})")
    parser.add_argument("--no-memory-probe", action="store_true",
                        help="disable GTT/meminfo sampling")
    parser.add_argument("--allow-gtt-increase", action="store_true",
                        help="do not fail G-E2E when Mode 2a peak GTT delta exceeds i-default")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        prompt_sizes = _csv_ints(args.prompt_sizes)
        gen_sizes = _csv_ints(args.gen_sizes)
    except ValueError as exc:
        parser.error(str(exc))
    if args.ngl < 0:
        parser.error("--ngl must be >= 0")
    if not args.dry_run and not args.model:
        parser.error("--model is required unless --dry-run is given")
    if args.probe_interval <= 0:
        parser.error("--probe-interval must be > 0")

    plan = build_plan(
        model=args.model,
        llama_bench=args.llama_bench,
        ngl=args.ngl,
        prompt_sizes=prompt_sizes,
        gen_sizes=gen_sizes,
        plugin=args.plugin,
        dialect=args.bench_dialect,
        gtt_path=args.gtt_used_path,
        meminfo_path=args.meminfo_path,
        require_gtt_drop=not args.allow_gtt_increase,
    )

    if args.dry_run:
        report = plan
        # Surface the collectors' current readings so --dry-run validates them
        # without needing a GGUF file or a llama-bench run.
        report["memory_probe"] = {
            "enabled": not args.no_memory_probe,
            "gtt_used": read_gtt_used(args.gtt_used_path),
            "meminfo": read_meminfo(path=args.meminfo_path),
        }
    else:
        report = dict(plan)
        report["dry_run"] = False
        if not os.access(args.llama_bench, os.X_OK) and shutil.which(args.llama_bench) is None:
            report["warnings"].append(f"llama-bench not executable: {args.llama_bench}")
            report["results"] = {}
            report["gates"] = {}
            report["ok"] = False
        else:
            executed = execute_plan(
                plan, args.timeout,
                gtt_path=args.gtt_used_path,
                meminfo_path=args.meminfo_path,
                probe_interval=args.probe_interval,
                monitor_memory=not args.no_memory_probe,
            )
            report.update(executed)
            report["ok"] = compute_overall_ok(report["results"], report["gates"])

    payload = json.dumps(report, indent=2, sort_keys=False)
    if args.out:
        out_path = os.path.abspath(args.out)
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            handle.write(payload + "\n")
        print(f"wrote {out_path}", file=sys.stderr)

    print(payload)
    if args.dry_run:
        return 0
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
