#!/usr/bin/env python3
"""End-to-end Hybrid NPU+iGPU Evaluation Harness for ggml-xdna.

Runs a 4-row llama-bench before-vs-after matrix (stock default, stock --no-host,
plugin inert G-DEV, and hybrid Mode 2a NPU+iGPU with T1 profile telemetry),
captures UMA/GTT/XDNA_Host memory pressure via MemoryMonitor, snapshots hardware
provenance and thermals before/after, and optionally runs a 2-turn KV-cache +
greedy coherence check via unmodified llama-cli.

Stdlib only. `--dry-run` emits the full JSON plan without running llama-bench,
llama-cli, or touching /dev/accel/accel0.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent


def _load_baselines_module():
    path = SCRIPT_DIR / "run_stock_baselines.py"
    spec = importlib.util.spec_from_file_location("run_stock_baselines", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_stock_baselines"] = mod
    spec.loader.exec_module(mod)
    return mod


_sb = _load_baselines_module()

MemoryMonitor = _sb.MemoryMonitor
read_gtt_used = _sb.read_gtt_used
read_meminfo = _sb.read_meminfo
_run_baseline = _sb._run_baseline
evaluate_g_dev = _sb.evaluate_g_dev
evaluate_g_e2e = _sb.evaluate_g_e2e
index_by_shape = _sb.index_by_shape

SCHEMA = "ggml-xdna/hybrid-eval/v1"
STATS_SCHEMA = "ggml-xdna-stats-v1"

PROFILES = ("qwen25-1.5b", "qwen35-9b", "qwen38-27b", "inkling2-mini", "auto")

DEFAULT_NGL = 14
DEFAULT_REPS = 3
DEFAULT_PROMPT_SIZES = "512"
DEFAULT_GEN_SIZES = "64"
DEFAULT_UBATCH = 512
DEFAULT_BATCH = 2048
DEFAULT_COOLDOWN_SEC = 2.0
DEFAULT_TIMEOUT = 900
DEFAULT_KV_MAX_TOKENS = 48

DEFAULT_PLUGIN = str(REPO_ROOT / "build" / "libggml-xdna.so")
DEFAULT_LLAMA_BENCH = _sb.DEFAULT_LLAMA_BENCH
DEFAULT_LLAMA_CLI = os.path.expanduser("~/llama.cpp/build/bin/llama-cli")
DEFAULT_LLAMA_CPP_DIR = os.path.expanduser("~/llama.cpp")

DEFAULT_VRAM_TOTAL_PATH = "/sys/class/drm/card1/device/mem_info_vram_total"
DEFAULT_GTT_TOTAL_PATH = "/sys/class/drm/card1/device/mem_info_gtt_total"
DEFAULT_NPU_BDF = "0000:05:00.1"
DEFAULT_ACCEL_SYSFS = "/sys/class/accel/accel0/device"

ROW_STOCK_DEFAULT = "before_stock_default"
ROW_STOCK_NO_HOST = "before_stock_no_host"
ROW_PLUGIN_INERT = "after_plugin_inert"
ROW_HYBRID_ACCEL = "after_hybrid_npu_igpu"

KV_CODE_WORD = "ORBIT-742"
KV_TURN1_PROMPT = (
    "Please read these brief calibration instructions carefully and store the "
    "verification token in your working memory for the follow-up question in "
    "our next turn. The exact verification code word you must remember verbatim "
    f"is {KV_CODE_WORD}. Do not alter the hyphen or digits, and reply only with OK."
)
KV_TURN2_PROMPT = "What exact code word did I ask you to remember?"

_AMBIENT_XDNA_ENV_PREFIXES = ("GGML_XDNA_",)
_AMBIENT_EXACT_ENV_KEYS = ("GGML_BACKEND_PATH",)


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------
def _read_text(path: str | Path) -> str | None:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _read_int(path: str | Path) -> int | None:
    text = _read_text(path)
    if not text:
        return None
    try:
        return int(text, 0)
    except ValueError:
        return None


def _bytes_to_mib(val: int | float | None) -> float | None:
    if val is None:
        return None
    return round(float(val) / (1024.0 * 1024.0), 2)


def _bytes_to_gib(val: int | float | None) -> float | None:
    if val is None:
        return None
    return round(float(val) / (1024.0 * 1024.0 * 1024.0), 2)


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _run_quick_cmd(argv: list[str], timeout: float = 5.0) -> tuple[int | None, str, str]:
    try:
        proc = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except (OSError, subprocess.SubprocessError) as exc:
        return None, "", str(exc)


def _csv_ints(text: str) -> list[int]:
    return _sb._csv_ints(text)


# ---------------------------------------------------------------------------
# Provenance Stamp & Thermals
# ---------------------------------------------------------------------------
def _collect_llama_cpp_stamp(llama_cpp_dir: str) -> dict[str, Any]:
    repo = Path(llama_cpp_dir)
    info: dict[str, Any] = {
        "repo_dir": str(repo),
        "build": None,
        "commit_count": None,
        "short_sha": None,
        "full_sha": None,
        "dirty": None,
    }
    if not repo.is_dir():
        return info

    rc_cnt, out_cnt, _ = _run_quick_cmd(["git", "-C", str(repo), "rev-list", "--count", "HEAD"])
    rc_short, out_short, _ = _run_quick_cmd(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"])
    rc_full, out_full, _ = _run_quick_cmd(["git", "-C", str(repo), "rev-parse", "HEAD"])
    rc_st, out_st, _ = _run_quick_cmd(["git", "-C", str(repo), "status", "--porcelain"])

    short_sha = out_short.strip() if rc_short == 0 and out_short.strip() else None
    full_sha = out_full.strip() if rc_full == 0 and out_full.strip() else None
    cnt_int: int | None = None
    if rc_cnt == 0 and out_cnt.strip().isdigit():
        cnt_int = int(out_cnt.strip())

    info["commit_count"] = cnt_int
    info["short_sha"] = short_sha
    info["full_sha"] = full_sha
    if cnt_int is not None and short_sha:
        info["build"] = f"b{cnt_int}-{short_sha}"
    elif short_sha:
        info["build"] = short_sha
    if rc_st == 0:
        info["dirty"] = bool(out_st.strip())
    return info


def _collect_plugin_stamp(plugin_path: str | None) -> dict[str, Any]:
    if not plugin_path:
        return {"path": None, "exists": False, "size_bytes": None, "mtime_utc": None, "sha256": None, "abi": "ggml-backend-v2"}
    p = Path(plugin_path).resolve()
    exists = p.is_file()
    size_bytes = None
    mtime_utc = None
    sha256 = None
    if exists:
        try:
            st = p.stat()
            size_bytes = st.st_size
            mtime_utc = _dt.datetime.fromtimestamp(st.st_mtime, tz=_dt.timezone.utc).isoformat()
        except OSError:
            pass
        sha256 = _sha256_file(p)
    return {
        "path": str(p),
        "exists": exists,
        "size_bytes": size_bytes,
        "mtime_utc": mtime_utc,
        "sha256": sha256,
        "abi": "ggml-backend-v2",
    }


def _parse_xrt_kv_output(text: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        k = key.strip()
        v = val.strip()
        if k and v and k not in parsed:
            parsed[k] = v
    return parsed


def _collect_npu_stamp(probe_device: bool = True) -> dict[str, Any]:
    sysfs = Path(DEFAULT_ACCEL_SYSFS)
    info: dict[str, Any] = {
        "bdf": DEFAULT_NPU_BDF,
        "xrt_version": None,
        "amdxdna_version": None,
        "npu_fw_version": _read_text(sysfs / "fw_version"),
        "npu_device_name": _read_text(sysfs / "vbnv"),
        "power_mode": None,
        "probed_via_xrt_smi": False,
    }
    if not probe_device or shutil.which("xrt-smi") is None:
        return info

    rc_ver, out_ver, err_ver = _run_quick_cmd(["xrt-smi", "--version"])
    ver_kv = _parse_xrt_kv_output(out_ver + "\n" + err_ver) if rc_ver == 0 else {}
    if "Version" in ver_kv:
        info["xrt_version"] = ver_kv["Version"]
    if "amdxdna Version" in ver_kv:
        info["amdxdna_version"] = ver_kv["amdxdna Version"]
    if "NPU Firmware Version" in ver_kv and not info["npu_fw_version"]:
        info["npu_fw_version"] = ver_kv["NPU Firmware Version"]

    for argv in (
        ["xrt-smi", "examine", "-r", "all", "-d", DEFAULT_NPU_BDF],
        ["xrt-smi", "examine", "-r", "platform"],
    ):
        rc_ex, out_ex, err_ex = _run_quick_cmd(argv, timeout=8.0)
        if rc_ex != 0 and not out_ex:
            continue
        combined = out_ex + "\n" + err_ex
        kv = _parse_xrt_kv_output(combined)
        info["probed_via_xrt_smi"] = True
        info["xrt_version"] = info["xrt_version"] or kv.get("Version")
        info["amdxdna_version"] = info["amdxdna_version"] or kv.get("amdxdna Version")
        info["npu_fw_version"] = kv.get("NPU Firmware Version") or info["npu_fw_version"]
        for dev_key in ("Device Name", "Name", "VBNV", "Platform"):
            if dev_key in kv:
                info["npu_device_name"] = kv[dev_key]
                break
        m_pm = re.search(r"(?im)^\s*Power Mode\s*:\s*(.+?)\s*$", combined)
        if m_pm:
            info["power_mode"] = m_pm.group(1).strip()
        if info["power_mode"] or info["npu_device_name"]:
            break

    return info


def _read_cpu_model() -> str | None:
    text = _read_text("/proc/cpuinfo")
    if not text:
        return None
    for line in text.splitlines():
        if line.lower().startswith("model name"):
            _, _, rhs = line.partition(":")
            val = rhs.strip()
            if val:
                return val
    return None


def collect_build_stamp(
    plugin_path: str | None = DEFAULT_PLUGIN,
    llama_cpp_dir: str = DEFAULT_LLAMA_CPP_DIR,
    llama_bench: str = DEFAULT_LLAMA_BENCH,
    llama_cli: str = DEFAULT_LLAMA_CLI,
    meminfo_path: str = _sb.DEFAULT_MEMINFO_PATH,
    vram_total_path: str = DEFAULT_VRAM_TOTAL_PATH,
    gtt_total_path: str = DEFAULT_GTT_TOTAL_PATH,
    probe_device: bool = True,
) -> dict[str, Any]:
    """Captures full software build & hardware provenance metadata."""
    mem = read_meminfo(keys=("MemTotal",), path=meminfo_path)
    mem_total = mem.get("MemTotal")
    vram_total = _read_int(vram_total_path)
    gtt_total = _read_int(gtt_total_path)

    return {
        "timestamp_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "llama_cpp": _collect_llama_cpp_stamp(llama_cpp_dir),
        "binaries": {
            "llama_bench": llama_bench,
            "llama_bench_exists": Path(llama_bench).is_file(),
            "llama_cli": llama_cli,
            "llama_cli_exists": Path(llama_cli).is_file(),
        },
        "plugin": _collect_plugin_stamp(plugin_path),
        "npu": _collect_npu_stamp(probe_device=probe_device),
        "host": {
            "kernel_release": platform.release(),
            "machine": platform.machine(),
            "cpu_model": _read_cpu_model(),
            "mem_total_bytes": mem_total,
            "mem_total_gib": _bytes_to_gib(mem_total),
            "vram_total_bytes": vram_total,
            "vram_total_mib": _bytes_to_mib(vram_total),
            "gtt_total_bytes": gtt_total,
            "gtt_total_mib": _bytes_to_mib(gtt_total),
        },
    }


def _parse_sensors_output(text: str) -> dict[str, float | None]:
    out: dict[str, float | None] = {
        "cpu_tctl_c": None,
        "igpu_edge_c": None,
        "igpu_ppt_w": None,
        "nvme_composite_c": None,
    }
    section = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            section = ""
            continue
        if ":" not in line and not line.startswith("Adapter:"):
            section = line.lower()
            continue
        if line.startswith("Tctl:") and ("k10temp" in section or out["cpu_tctl_c"] is None):
            m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?C", line)
            if m:
                out["cpu_tctl_c"] = float(m.group(1))
        elif line.startswith("edge:") and ("amdgpu" in section or out["igpu_edge_c"] is None):
            m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?C", line)
            if m:
                out["igpu_edge_c"] = float(m.group(1))
        elif line.startswith("PPT:") and ("amdgpu" in section or out["igpu_ppt_w"] is None):
            m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*W\b", line)
            if m:
                out["igpu_ppt_w"] = float(m.group(1))
        elif line.startswith("Composite:") and ("nvme" in section or out["nvme_composite_c"] is None):
            m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*°?C", line)
            if m:
                out["nvme_composite_c"] = float(m.group(1))
    return out


def _read_sysfs_thermal_zones() -> dict[str, float]:
    zones: dict[str, float] = {}
    base = Path("/sys/class/thermal")
    if not base.is_dir():
        return zones
    for zone in sorted(base.glob("thermal_zone*")):
        ztype = _read_text(zone / "type") or zone.name
        ztemp = _read_int(zone / "temp")
        if ztemp is not None:
            zones[ztype] = round(ztemp / 1000.0, 2)
    return zones


def read_thermals() -> dict[str, Any]:
    """Captures CPU Tctl, iGPU edge/PPT, NVMe Composite via sensors (with sysfs fallback)."""
    snap: dict[str, Any] = {
        "timestamp_utc": _dt.datetime.now(tz=_dt.timezone.utc).isoformat(),
        "source": "unavailable",
        "cpu_tctl_c": None,
        "igpu_edge_c": None,
        "igpu_ppt_w": None,
        "nvme_composite_c": None,
        "thermal_zones_c": {},
    }
    if shutil.which("sensors") is not None:
        rc, stdout, _ = _run_quick_cmd(["sensors"], timeout=5.0)
        if rc == 0 and stdout.strip():
            snap["source"] = "sensors"
            snap.update(_parse_sensors_output(stdout))

    zones = _read_sysfs_thermal_zones()
    snap["thermal_zones_c"] = zones
    if snap["source"] == "unavailable" and zones:
        snap["source"] = "sysfs"
    if snap["cpu_tctl_c"] is None:
        for key, temp_c in zones.items():
            if any(tok in key.lower() for tok in ("k10temp", "tctl", "x86_pkg", "acpitz")):
                snap["cpu_tctl_c"] = temp_c
                break
    return snap


def compute_thermal_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float | None]:
    keys = ("cpu_tctl_c", "igpu_edge_c", "igpu_ppt_w", "nvme_composite_c")
    delta: dict[str, float | None] = {}
    for k in keys:
        b = before.get(k)
        a = after.get(k)
        delta[k] = round(a - b, 2) if (b is not None and a is not None) else None
    return delta


# ---------------------------------------------------------------------------
# Stats Parsing (ggml-xdna-stats-v1)
# ---------------------------------------------------------------------------
def parse_npu_stats(stats_path: str | Path) -> dict[str, Any]:
    """Parses ggml-xdna-stats-v1 JSON and derives effective wall/kernel TFLOPS."""
    p = Path(stats_path)
    if not p.is_file():
        return {
            "present": False,
            "error": f"stats file not produced: {p}",
            "npu_dispatched_ok": False,
        }
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {
            "present": False,
            "error": f"invalid stats JSON ({p}): {exc}",
            "npu_dispatched_ok": False,
        }

    dispatches = int(raw.get("npu_t1_dispatches", 0) or 0)
    slices = int(raw.get("npu_t1_slices", 0) or 0)
    flops = int(raw.get("npu_t1_flops", 0) or 0)
    wall_us = int(raw.get("npu_t1_us", 0) or 0)
    kernel_us = int(raw.get("npu_t1_kernel_us", 0) or 0)
    fb_no_bundle = int(raw.get("cpu_fallbacks_no_bundle", 0) or 0)
    fb_other = int(raw.get("cpu_fallbacks_other", 0) or 0)
    hw_faults = int(raw.get("hw_faults", 0) or 0)

    eff_wall_tflops = (flops / (wall_us * 1e6)) if wall_us > 0 else None
    eff_kernel_tflops = (flops / (kernel_us * 1e6)) if kernel_us > 0 else None

    per_shape_in = raw.get("per_shape") or {}
    per_shape_out: dict[str, Any] = {}
    for shape_key, sv in per_shape_in.items():
        if not isinstance(sv, dict):
            continue
        s_flops = int(sv.get("flops", 0) or 0)
        s_us = int(sv.get("us", 0) or 0)
        per_shape_out[shape_key] = {
            "dispatches": int(sv.get("dispatches", 0) or 0),
            "slices": int(sv.get("slices", 0) or 0),
            "flops": s_flops,
            "us": s_us,
            "effective_wall_tflops": round(s_flops / (s_us * 1e6), 4) if s_us > 0 else None,
        }

    # Note: cpu_fallbacks_no_bundle > 0 is expected (e.g. small N=32/N=48 SSM layers).
    return {
        "present": True,
        "schema": raw.get("schema"),
        "profile": raw.get("profile"),
        "fast_math": bool(raw.get("fast_math")),
        "accel_mode": bool(raw.get("accel_mode")),
        "npu_t1_dispatches": dispatches,
        "npu_t1_slices": slices,
        "npu_t1_flops": flops,
        "npu_t1_us": wall_us,
        "npu_t1_kernel_us": kernel_us,
        "effective_wall_tflops": round(eff_wall_tflops, 4) if eff_wall_tflops is not None else None,
        "effective_kernel_tflops": round(eff_kernel_tflops, 4) if eff_kernel_tflops is not None else None,
        "cpu_fallbacks_no_bundle": fb_no_bundle,
        "cpu_fallbacks_other": fb_other,
        "hw_faults": hw_faults,
        "npu_dispatched_ok": (dispatches > 0 and hw_faults == 0),
        "per_shape": per_shape_out,
    }


# ---------------------------------------------------------------------------
# Planning (4-row llama-bench matrix + optional --check-kv plan)
# ---------------------------------------------------------------------------
def resolve_fast_math(profile: str, fast_math_flag: bool | None) -> bool:
    if fast_math_flag is not None:
        return fast_math_flag
    return profile != "auto"


def _bench_argv(
    llama_bench: str,
    model: str,
    ngl: int,
    reps: int,
    prompt_sizes: list[int],
    gen_sizes: list[int],
    batch: int,
    ubatch: int,
    threads: int | None,
    extra: list[str],
) -> list[str]:
    argv = [
        llama_bench,
        "-m", model,
        "-ngl", str(ngl),
        "-r", str(reps),
        "-p", ",".join(str(v) for v in prompt_sizes),
        "-n", ",".join(str(v) for v in gen_sizes),
        "-b", str(batch),
        "-ub", str(ubatch),
    ]
    if threads is not None:
        argv.extend(["-t", str(threads)])
    argv.extend(extra)
    argv.extend(["-o", "json"])
    return argv


def _cli_kv_argv(
    llama_cli: str,
    model: str,
    ngl: int,
    kv_max_tokens: int,
    threads: int | None,
    transcript_path: str,
) -> list[str]:
    # Every flag verified against llama-cli --help on llama.cpp b1-ece963f.
    # Pass -dev Vulkan0 so llama-cli triggers ggml_backend_load_all() and honors
    # GGML_BACKEND_PATH even though it links libggml-cpu / libggml-vulkan directly.
    argv = [
        llama_cli,
        "-m", model,
        "-ngl", str(ngl),
        "-dev", "Vulkan0",
        "-n", str(kv_max_tokens),
        "-c", "2048",
        "--temp", "0",
        "--seed", "42",
        "--no-warmup",
        "--simple-io",
        "--color", "off",
        "--show-timings",
        "-cnv",
        "--reasoning", "off",
        "-o", transcript_path,
    ]
    if threads is not None:
        argv.extend(["-t", str(threads)])
    return argv


def build_eval_plan(args: argparse.Namespace) -> dict[str, Any]:
    prompt_sizes = _csv_ints(args.prompt_sizes)
    gen_sizes = _csv_ints(args.gen_sizes)
    model_arg = str(Path(args.model).expanduser()) if args.model else "<model.gguf>"
    plugin_abs = str(Path(args.plugin).expanduser().resolve()) if args.plugin else None
    fast_math = resolve_fast_math(args.profile, args.fast_math_flag)

    warnings: list[str] = []
    if args.model and not Path(model_arg).is_file():
        warnings.append(f"--model does not exist on disk: {model_arg}")
    if plugin_abs and not Path(plugin_abs).is_file():
        warnings.append(f"--plugin does not exist on disk: {plugin_abs}")

    bench_rows: list[dict[str, Any]] = []

    if not args.skip_stock_default:
        bench_rows.append({
            "id": ROW_STOCK_DEFAULT,
            "description": "stock llama-bench Vulkan_Host + op-offload (no plugin)",
            "argv": _bench_argv(
                args.llama_bench, model_arg, args.ngl, args.reps,
                prompt_sizes, gen_sizes, args.batch, args.ubatch, args.threads, [],
            ),
            "env": {},
            "clean_xdna_env": True,
        })

    bench_rows.append({
        "id": ROW_STOCK_NO_HOST,
        "description": "stock llama-bench --no-host 1 (CPU_REPACK host layers)",
        "argv": _bench_argv(
            args.llama_bench, model_arg, args.ngl, args.reps,
            prompt_sizes, gen_sizes, args.batch, args.ubatch, args.threads, ["--no-host", "1"],
        ),
        "env": {},
        "clean_xdna_env": True,
    })

    if plugin_abs:
        if not args.skip_inert:
            bench_rows.append({
                "id": ROW_PLUGIN_INERT,
                "description": "plugin loaded with GGML_XDNA_MODE unset (G-DEV inert check, +-2%)",
                "argv": _bench_argv(
                    args.llama_bench, model_arg, args.ngl, args.reps,
                    prompt_sizes, gen_sizes, args.batch, args.ubatch, args.threads, [],
                ),
                "env": {"GGML_BACKEND_PATH": plugin_abs},
                "clean_xdna_env": True,
            })

        hybrid_env = {
            "GGML_BACKEND_PATH": plugin_abs,
            "GGML_XDNA_MODE": "accel",
            "GGML_XDNA_PROFILE": args.profile,
            "GGML_XDNA_FAST_MATH": "1" if fast_math else "0",
            "GGML_XDNA_STATS": "1",
            "GGML_XDNA_STATS_OUT": "<temp_stats.json>",
        }
        if args.profile_dir:
            hybrid_env["GGML_XDNA_PROFILE_DIR"] = str(Path(args.profile_dir).expanduser().resolve())
        bench_rows.append({
            "id": ROW_HYBRID_ACCEL,
            "description": "hybrid NPU T1 + iGPU Vulkan0 Mode 2a with live dispatch stats",
            "argv": _bench_argv(
                args.llama_bench, model_arg, args.ngl, args.reps,
                prompt_sizes, gen_sizes, args.batch, args.ubatch, args.threads, [],
            ),
            "env": hybrid_env,
            "clean_xdna_env": True,
        })
    else:
        warnings.append("--plugin omitted: after_plugin_inert and after_hybrid_npu_igpu rows skipped")

    kv_plan: list[dict[str, Any]] = []
    if args.check_kv:
        kv_plan.append({
            "id": "stock_kv",
            "description": "2-turn greedy KV coherence baseline via unmodified llama-cli (no plugin)",
            "argv": _cli_kv_argv(
                args.llama_cli, model_arg, args.ngl, args.kv_max_tokens,
                args.threads, "<temp_stock_kv_transcript.txt>",
            ),
            "env": {},
            "clean_xdna_env": True,
            "prompts": [KV_TURN1_PROMPT, KV_TURN2_PROMPT],
            "expected_code_word": KV_CODE_WORD,
        })
        if plugin_abs:
            hybrid_kv_env = {
                "GGML_BACKEND_PATH": plugin_abs,
                "GGML_XDNA_MODE": "accel",
                "GGML_XDNA_PROFILE": args.profile,
                "GGML_XDNA_FAST_MATH": "1" if fast_math else "0",
                "GGML_XDNA_STATS": "1",
                "GGML_XDNA_STATS_OUT": "<temp_kv_stats.json>",
            }
            if args.profile_dir:
                hybrid_kv_env["GGML_XDNA_PROFILE_DIR"] = str(Path(args.profile_dir).expanduser().resolve())
            kv_plan.append({
                "id": "hybrid_kv",
                "description": "2-turn greedy KV coherence via llama-cli on hybrid Vulkan0 + XDNA0",
                "argv": _cli_kv_argv(
                    args.llama_cli, model_arg, args.ngl, args.kv_max_tokens,
                    args.threads, "<temp_hybrid_kv_transcript.txt>",
                ),
                "env": hybrid_kv_env,
                "clean_xdna_env": True,
                "prompts": [KV_TURN1_PROMPT, KV_TURN2_PROMPT],
                "expected_code_word": KV_CODE_WORD,
            })

    return {
        "schema": SCHEMA,
        "dry_run": bool(args.dry_run),
        "config": {
            "model": model_arg if args.model else None,
            "profile": args.profile,
            "fast_math": fast_math,
            "profile_dir": str(Path(args.profile_dir).expanduser().resolve()) if args.profile_dir else None,
            "ngl": args.ngl,
            "reps": args.reps,
            "prompt_sizes": prompt_sizes,
            "gen_sizes": gen_sizes,
            "batch": args.batch,
            "ubatch": args.ubatch,
            "threads": args.threads,
            "plugin": plugin_abs,
            "llama_bench": args.llama_bench,
            "llama_cli": args.llama_cli,
            "cooldown_sec": args.cooldown_sec,
            "timeout": args.timeout,
            "skip_stock_default": bool(args.skip_stock_default),
            "skip_inert": bool(args.skip_inert),
            "check_kv": bool(args.check_kv),
            "kv_max_tokens": args.kv_max_tokens,
            "bench_dialect": _sb.DIALECT_PINNED,
        },
        "bench_plan": bench_rows,
        "kv_plan": kv_plan,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Subprocess Execution (isolated ambient env + MemoryMonitor)
# ---------------------------------------------------------------------------
class _CleanXdnaEnv:
    """Temporarily strips ambient GGML_XDNA_* / GGML_BACKEND_PATH from os.environ."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self._saved: dict[str, str] = {}

    def __enter__(self):
        if not self.enabled:
            return self
        for k in list(os.environ.keys()):
            if k in _AMBIENT_EXACT_ENV_KEYS or k.startswith(_AMBIENT_XDNA_ENV_PREFIXES):
                self._saved[k] = os.environ.pop(k)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            os.environ.update(self._saved)
        return False


def _run_bench_row(
    entry: dict[str, Any],
    timeout: float,
    gtt_path: str,
    meminfo_path: str,
    probe_interval: float,
    monitor_memory: bool,
) -> dict[str, Any]:
    row_entry = dict(entry)
    row_env = dict(entry.get("env") or {})
    wants_stats = row_env.get("GGML_XDNA_STATS_OUT") == "<temp_stats.json>"

    with tempfile.TemporaryDirectory(prefix="ggml_xdna_eval_") as tmp_dir:
        stats_file = Path(tmp_dir) / "stats.json"
        if wants_stats:
            row_env["GGML_XDNA_STATS_OUT"] = str(stats_file)
        row_entry["env"] = row_env

        with _CleanXdnaEnv(enabled=bool(entry.get("clean_xdna_env", True))):
            result = _run_baseline(
                row_entry,
                timeout=timeout,
                gtt_path=gtt_path,
                meminfo_path=meminfo_path,
                probe_interval=probe_interval,
                monitor_memory=monitor_memory,
            )

        if wants_stats:
            result["npu_stats"] = parse_npu_stats(stats_file)
        result["env"] = row_env
        return result


def parse_llama_cli_transcript(transcript_text: str) -> list[dict[str, str]]:
    """Extracts User/Assistant turns from llama-cli `-o <transcript>` output."""
    turns: list[dict[str, str]] = []
    pattern = re.compile(
        r"User:\n(.*?)\n\nAssistant:\n(.*?)(?=\n\nUser:\n|\Z)",
        re.DOTALL,
    )
    for m in pattern.finditer(transcript_text):
        turns.append({
            "user": m.group(1).strip(),
            "assistant": m.group(2).strip(),
        })
    return turns


def parse_llama_cli_timings(stdout_text: str) -> list[dict[str, float]]:
    """Parses `[ Prompt: X.X t/s | Generation: Y.Y t/s ]` lines from llama-cli."""
    timings: list[dict[str, float]] = []
    for m in re.finditer(
        r"\[\s*Prompt:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\|\s*Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\]",
        stdout_text,
    ):
        timings.append({
            "prompt_tps": float(m.group(1)),
            "generation_tps": float(m.group(2)),
        })
    return timings


def _fallback_turns_from_stdout(stdout_text: str) -> list[dict[str, str]]:
    """Fallback turn parser when `-o` transcript file is empty or absent."""
    cleaned = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", stdout_text)
    blocks = re.split(r"(?m)^>\s*", cleaned)
    turns: list[dict[str, str]] = []
    for blk in blocks[1:]:
        lines = blk.splitlines()
        if not lines:
            continue
        user_line = lines[0].strip()
        if user_line.startswith("/exit"):
            continue
        rest = "\n".join(lines[1:])
        rest = re.sub(
            r"\[\s*Prompt:.*?Generation:.*?\]",
            "",
            rest,
            flags=re.DOTALL,
        )
        rest = rest.replace("Exiting...", "").strip()
        turns.append({"user": user_line, "assistant": rest})
    return turns


def _run_kv_mode(
    entry: dict[str, Any],
    timeout: float,
    gtt_path: str,
    meminfo_path: str,
    probe_interval: float,
    monitor_memory: bool,
) -> dict[str, Any]:
    row_env = dict(entry.get("env") or {})
    wants_stats = row_env.get("GGML_XDNA_STATS_OUT") == "<temp_kv_stats.json>"
    prompts = entry.get("prompts") or [KV_TURN1_PROMPT, KV_TURN2_PROMPT]
    expected_code = str(entry.get("expected_code_word") or KV_CODE_WORD)
    stdin_payload = "\n".join(prompts) + "\n/exit\n"

    with tempfile.TemporaryDirectory(prefix="ggml_xdna_kv_") as tmp_dir:
        tmp = Path(tmp_dir)
        transcript_path = tmp / "transcript.txt"
        stats_path = tmp / "kv_stats.json"

        argv = [
            str(transcript_path) if tok.endswith("transcript.txt>") else tok
            for tok in entry["argv"]
        ]
        if wants_stats:
            row_env["GGML_XDNA_STATS_OUT"] = str(stats_path)

        monitor = MemoryMonitor(
            gtt_path=gtt_path,
            meminfo_path=meminfo_path,
            interval=probe_interval,
            enabled=monitor_memory,
        )

        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_fh, \
                tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_fh, \
                _CleanXdnaEnv(enabled=bool(entry.get("clean_xdna_env", True))):
            env = dict(os.environ)
            env.update(row_env)
            t0 = time.monotonic()
            timed_out = False
            returncode = None
            try:
                with monitor:
                    proc = subprocess.Popen(
                        argv,
                        env=env,
                        stdin=subprocess.PIPE,
                        stdout=out_fh,
                        stderr=err_fh,
                        text=True,
                    )
                    if proc.stdin is not None:
                        proc.stdin.write(stdin_payload)
                        proc.stdin.close()
                    deadline = time.monotonic() + timeout if timeout and timeout > 0 else None
                    while proc.poll() is None:
                        if deadline is not None and time.monotonic() >= deadline:
                            proc.kill()
                            proc.wait()
                            timed_out = True
                            break
                        monitor.poll()
                        time.sleep(max(probe_interval, 0.01))
                    returncode = proc.returncode
            except (OSError, subprocess.SubprocessError) as exc:
                return {
                    "id": entry["id"],
                    "status": "error",
                    "error": str(exc),
                    "argv": argv,
                    "memory": monitor.summary(),
                }
            wall_sec = round(time.monotonic() - t0, 3)
            out_fh.seek(0)
            err_fh.seek(0)
            stdout = out_fh.read()
            stderr = err_fh.read()

        memory = monitor.summary()
        transcript_text = _read_text(transcript_path) or ""
        turns = parse_llama_cli_transcript(transcript_text)
        if not turns:
            turns = _fallback_turns_from_stdout(stdout)
        timings = parse_llama_cli_timings(stdout)

        turn1_resp = turns[0]["assistant"] if len(turns) >= 1 else ""
        turn2_resp = turns[1]["assistant"] if len(turns) >= 2 else ""
        kv_recall_ok = expected_code in turn2_resp

        avg_prompt_tps = (
            round(sum(t["prompt_tps"] for t in timings) / len(timings), 2)
            if timings else None
        )
        avg_gen_tps = (
            round(sum(t["generation_tps"] for t in timings) / len(timings), 2)
            if timings else None
        )

        out: dict[str, Any] = {
            "id": entry["id"],
            "status": "timeout" if timed_out else ("ok" if returncode == 0 else "failed"),
            "returncode": returncode,
            "wall_sec": wall_sec,
            "argv": argv,
            "env": row_env,
            "turn1_prompt": prompts[0] if len(prompts) >= 1 else None,
            "turn1_response": turn1_resp,
            "turn2_prompt": prompts[1] if len(prompts) >= 2 else None,
            "turn2_response": turn2_resp,
            "expected_code_word": expected_code,
            "kv_recall_ok": kv_recall_ok,
            "turn_timings": timings,
            "avg_prompt_tps": avg_prompt_tps,
            "avg_generation_tps": avg_gen_tps,
            "memory": memory,
        }
        if returncode != 0 or timed_out or not turns:
            out["stderr_tail"] = (stderr or "")[-2000:]
        if wants_stats:
            out["npu_stats"] = parse_npu_stats(stats_path)
        return out


# ---------------------------------------------------------------------------
# Before-vs-After Comparison & Gates
# ---------------------------------------------------------------------------
def _summarise_row_memory(mem: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(mem, dict):
        return {}
    gtt = mem.get("gtt_used") or {}
    mi = mem.get("meminfo") or {}
    unev = mi.get("Unevictable") or {}
    avail = mi.get("MemAvailable") or {}
    mlock = mi.get("Mlocked") or {}

    gtt_ret = gtt.get("retained")
    unev_ret = unev.get("retained")
    if gtt_ret is not None and unev_ret is not None:
        retained_zero_ok: bool | None = (gtt_ret == 0 and unev_ret == 0)
    elif gtt_ret is not None:
        retained_zero_ok = (gtt_ret == 0)
    elif unev_ret is not None:
        retained_zero_ok = (unev_ret == 0)
    else:
        retained_zero_ok = None

    avail_delta = avail.get("delta")
    avail_drop = (-avail_delta) if avail_delta is not None else None

    return {
        "gtt_used_before_mib": _bytes_to_mib(gtt.get("before")),
        "gtt_used_peak_mib": _bytes_to_mib(gtt.get("peak")),
        "gtt_used_after_mib": _bytes_to_mib(gtt.get("after")),
        "gtt_used_delta_bytes": gtt.get("delta"),
        "gtt_used_delta_mib": _bytes_to_mib(gtt.get("delta")),
        "gtt_used_retained_bytes": gtt_ret,
        "xdna_host_unevictable_delta_bytes": unev.get("delta"),
        "xdna_host_unevictable_delta_mib": _bytes_to_mib(unev.get("delta")),
        "xdna_host_unevictable_retained_bytes": unev_ret,
        "uma_mem_available_drop_bytes": avail_drop,
        "uma_mem_available_drop_mib": _bytes_to_mib(avail_drop),
        "mlocked_delta_mib": _bytes_to_mib(mlock.get("delta")),
        "retained_zero_ok": retained_zero_ok,
    }


def _compare_bench_pair(base_rows: list[dict], after_rows: list[dict]) -> list[dict[str, Any]]:
    base = index_by_shape(base_rows)
    cand = index_by_shape(after_rows)
    comparisons: list[dict[str, Any]] = []
    for shape, b_row in base.items():
        a_row = cand.get(shape)
        if a_row is None:
            continue
        b_ts = float(b_row["avg_ts"])
        a_ts = float(a_row["avg_ts"])
        speedup = (a_ts / b_ts) if b_ts > 0 else None
        delta_pct = ((a_ts - b_ts) / b_ts * 100.0) if b_ts > 0 else None
        phase = "decode" if (b_row["n_prompt"] == 0 and b_row["n_gen"] > 0) else "prefill"
        comparisons.append({
            "shape": shape,
            "phase": phase,
            "before_avg_ts": round(b_ts, 3),
            "before_stddev_ts": round(float(b_row["stddev_ts"]), 3),
            "after_avg_ts": round(a_ts, 3),
            "after_stddev_ts": round(float(a_row["stddev_ts"]), 3),
            "speedup_x": round(speedup, 4) if speedup is not None else None,
            "delta_pct": round(delta_pct, 2) if delta_pct is not None else None,
        })
    return comparisons


def compute_comparison_and_gates(
    bench_results: dict[str, dict[str, Any]],
    kv_results: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    memory_summary = {
        row_id: _summarise_row_memory(res.get("memory"))
        for row_id, res in bench_results.items()
    }

    hybrid = bench_results.get(ROW_HYBRID_ACCEL, {})
    stock_def = bench_results.get(ROW_STOCK_DEFAULT, {})
    stock_nh = bench_results.get(ROW_STOCK_NO_HOST, {})
    inert = bench_results.get(ROW_PLUGIN_INERT, {})

    tps_vs_stock_default = (
        _compare_bench_pair(stock_def["rows"], hybrid["rows"])
        if stock_def.get("status") == "ok" and hybrid.get("status") == "ok"
        else []
    )
    tps_vs_stock_no_host = (
        _compare_bench_pair(stock_nh["rows"], hybrid["rows"])
        if stock_nh.get("status") == "ok" and hybrid.get("status") == "ok"
        else []
    )

    gtt_saved = None
    def_delta = (memory_summary.get(ROW_STOCK_DEFAULT) or {}).get("gtt_used_delta_bytes")
    hyb_delta = (memory_summary.get(ROW_HYBRID_ACCEL) or {}).get("gtt_used_delta_bytes")
    if def_delta is not None and hyb_delta is not None:
        saved_bytes = def_delta - hyb_delta
        gtt_saved = {
            "stock_default_delta_mib": _bytes_to_mib(def_delta),
            "hybrid_delta_mib": _bytes_to_mib(hyb_delta),
            "saved_bytes": saved_bytes,
            "saved_mib": _bytes_to_mib(saved_bytes),
            "saved_pct": round((saved_bytes / def_delta) * 100.0, 2) if def_delta > 0 else None,
        }

    gates: dict[str, Any] = {}
    if stock_def.get("status") == "ok" and inert.get("status") == "ok":
        gates["G-DEV"] = evaluate_g_dev(stock_def["rows"], inert["rows"])
    if stock_def.get("status") == "ok" and hybrid.get("status") == "ok":
        gates["G-E2E"] = evaluate_g_e2e(
            stock_def["rows"],
            hybrid["rows"],
            baseline_memory=stock_def.get("memory"),
            mode2a_memory=hybrid.get("memory"),
            require_gtt_drop=True,
        )
    if hybrid:
        stats = hybrid.get("npu_stats") or {}
        gates["NPU-DISPATCH"] = {
            "ok": bool(stats.get("npu_dispatched_ok")),
            "npu_t1_dispatches": stats.get("npu_t1_dispatches", 0),
            "hw_faults": stats.get("hw_faults", 0),
            "cpu_fallbacks_no_bundle": stats.get("cpu_fallbacks_no_bundle", 0),
        }

    kv_cmp: dict[str, Any] = {}
    if kv_results:
        stock_kv = kv_results.get("stock_kv")
        hybrid_kv = kv_results.get("hybrid_kv")
        kv_ok = all(
            res.get("status") == "ok" and bool(res.get("kv_recall_ok"))
            for res in kv_results.values()
        )
        if hybrid_kv:
            h_stats = hybrid_kv.get("npu_stats") or {}
            if h_stats:
                kv_ok = kv_ok and bool(h_stats.get("npu_dispatched_ok"))
        kv_cmp = {
            "ok": kv_ok,
            "turn1_exact_match": (
                stock_kv.get("turn1_response") == hybrid_kv.get("turn1_response")
                if stock_kv and hybrid_kv and stock_kv.get("status") == "ok" and hybrid_kv.get("status") == "ok"
                else None
            ),
            "turn2_exact_match": (
                stock_kv.get("turn2_response") == hybrid_kv.get("turn2_response")
                if stock_kv and hybrid_kv and stock_kv.get("status") == "ok" and hybrid_kv.get("status") == "ok"
                else None
            ),
            "stock_recall_ok": stock_kv.get("kv_recall_ok") if stock_kv else None,
            "hybrid_recall_ok": hybrid_kv.get("kv_recall_ok") if hybrid_kv else None,
        }
        gates["KV-COHERENCE"] = kv_cmp

    comparison = {
        "tps_vs_stock_default": tps_vs_stock_default,
        "tps_vs_stock_no_host": tps_vs_stock_no_host,
        "memory_summary": memory_summary,
        "gtt_saved_vs_stock_default": gtt_saved,
        "kv_coherence": kv_cmp or None,
    }
    return comparison, gates


def compute_overall_ok(
    bench_results: dict[str, dict[str, Any]],
    gates: dict[str, Any],
) -> bool:
    if not bench_results:
        return False
    if any(row.get("status") != "ok" for row in bench_results.values()):
        return False
    return all(bool(gate.get("ok")) for gate in gates.values())


# ---------------------------------------------------------------------------
# Markdown Formatter
# ---------------------------------------------------------------------------
def _fmt_num(val: float | int | None, suffix: str = "", prec: int = 2) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return f"{val}{suffix}"
    return f"{val:.{prec}f}{suffix}"


def format_markdown_report(report: dict[str, Any]) -> str:
    cfg = report.get("config") or {}
    stamp = report.get("build_stamp") or {}
    lcpp = stamp.get("llama_cpp") or {}
    plug = stamp.get("plugin") or {}
    npu = stamp.get("npu") or {}
    host = stamp.get("host") or {}
    comp = report.get("comparison") or {}
    gates = report.get("gates") or {}
    bench_results = report.get("bench_results") or {}
    kv_results = report.get("kv_results") or {}
    thermals = report.get("thermals") or {}

    lines: list[str] = []
    lines.append(f"# ggml-xdna Hybrid NPU+iGPU Evaluation Report (`{cfg.get('profile')}`)")
    lines.append("")
    lines.append(f"- **Schema**: `{report.get('schema')}`")
    lines.append(f"- **Overall Status**: `{'PASS' if report.get('ok') else ('DRY_RUN' if report.get('dry_run') else 'FAIL')}`")
    lines.append(f"- **Model**: `{cfg.get('model')}` (`-ngl {cfg.get('ngl')}`, `-b {cfg.get('batch')}`, `-ub {cfg.get('ubatch')}`, `-r {cfg.get('reps')}`, `fast_math={cfg.get('fast_math')}`)")
    lines.append("")

    # 1. Build & Hardware Provenance Banner
    lines.append("## Build & Hardware Provenance")
    lines.append("")
    sha_short = (plug.get("sha256") or "")[:12] or "n/a"
    lines.append(
        f"- **llama.cpp**: `{lcpp.get('build') or 'n/a'}` (commit `{lcpp.get('full_sha') or 'n/a'}`, dirty=`{lcpp.get('dirty')}`)"
    )
    lines.append(
        f"- **ggml-xdna**: ABI `{plug.get('abi')}` | `{plug.get('path')}` | size `{_fmt_num(plug.get('size_bytes'), ' B')}` | sha256 `{sha_short}` | mtime `{plug.get('mtime_utc') or 'n/a'}`"
    )
    lines.append(
        f"- **NPU / XRT**: `{npu.get('npu_device_name') or 'n/a'}` (`{npu.get('bdf')}`) | XRT `{npu.get('xrt_version') or 'n/a'}` | amdxdna `{npu.get('amdxdna_version') or 'n/a'}` | FW `{npu.get('npu_fw_version') or 'n/a'}` | Power Mode `{npu.get('power_mode') or 'n/a'}`"
    )
    lines.append(
        f"- **Host UMA**: `{host.get('cpu_model') or 'n/a'}` | kernel `{host.get('kernel_release') or 'n/a'}` | RAM `{_fmt_num(host.get('mem_total_gib'), ' GiB')}` | iGPU VRAM `{_fmt_num(host.get('vram_total_mib'), ' MiB')}` | iGPU GTT `{_fmt_num(host.get('gtt_total_mib'), ' MiB')}`"
    )
    lines.append("")

    # 2. Before-vs-After TPS & Latency Table
    lines.append("## Before-vs-After Throughput (`llama-bench`)")
    lines.append("")
    lines.append("| Row | Status | Backends | Shape | Avg t/s | Stddev | Avg Latency (ms) |")
    lines.append("| --- | --- | --- | --- | ---: | ---: | ---: |")
    for row_id, res in bench_results.items():
        status = res.get("status", "unknown")
        rows = res.get("rows") or []
        if not rows:
            lines.append(f"| `{row_id}` | `{status}` | - | - | n/a | n/a | n/a |")
            continue
        for r in rows:
            avg_ns = r.get("avg_ns")
            lat_ms = (float(avg_ns) / 1e6) if avg_ns is not None else None
            lines.append(
                f"| `{row_id}` | `{status}` | `{r.get('backends')}` | `{r.get('shape')}` | "
                f"{_fmt_num(r.get('avg_ts'))} | {_fmt_num(r.get('stddev_ts'))} | {_fmt_num(lat_ms)} |"
            )
    lines.append("")

    for label, key in (
        ("Speedup vs `before_stock_default`", "tps_vs_stock_default"),
        ("Speedup vs `before_stock_no_host`", "tps_vs_stock_no_host"),
    ):
        pairs = comp.get(key) or []
        if pairs:
            lines.append(f"### {label}")
            lines.append("")
            lines.append("| Shape | Phase | Before (t/s) | After (t/s) | Speedup | Delta |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: |")
            for p in pairs:
                lines.append(
                    f"| `{p['shape']}` | `{p['phase']}` | {_fmt_num(p['before_avg_ts'])} | "
                    f"{_fmt_num(p['after_avg_ts'])} | {_fmt_num(p['speedup_x'], 'x')} | "
                    f"{_fmt_num(p['delta_pct'], '%')} |"
                )
            lines.append("")

    # 3. Hardware Silicon Proof Table
    hybrid_stats = (bench_results.get(ROW_HYBRID_ACCEL) or {}).get("npu_stats") or {}
    lines.append("## Hardware Silicon Proof (`ggml-xdna-stats-v1`)")
    lines.append("")
    if hybrid_stats.get("present"):
        lines.append("| Metric | Value |")
        lines.append("| --- | ---: |")
        for k in (
            "profile",
            "fast_math",
            "accel_mode",
            "npu_t1_dispatches",
            "npu_t1_slices",
            "npu_t1_flops",
            "npu_t1_us",
            "npu_t1_kernel_us",
            "effective_wall_tflops",
            "effective_kernel_tflops",
            "cpu_fallbacks_no_bundle",
            "cpu_fallbacks_other",
            "hw_faults",
            "npu_dispatched_ok",
        ):
            lines.append(f"| `{k}` | `{hybrid_stats.get(k)}` |")
        per_shape = hybrid_stats.get("per_shape") or {}
        if per_shape:
            lines.append("")
            lines.append("| Shape Key | Dispatches | Slices | FLOPs | Wall (us) | Wall TFLOPS |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for sk, sv in per_shape.items():
                lines.append(
                    f"| `{sk}` | {sv.get('dispatches')} | {sv.get('slices')} | "
                    f"{sv.get('flops')} | {sv.get('us')} | {_fmt_num(sv.get('effective_wall_tflops'), '', 4)} |"
                )
    else:
        lines.append(f"- No hybrid stats recorded (`{hybrid_stats.get('error', 'not run')}`).")
    lines.append("")

    # 4. UMA / GTT / XDNA_Host Actual Memory Table
    lines.append("## UMA / GTT / XDNA_Host Actual Memory")
    lines.append("")
    mem_summary = comp.get("memory_summary") or {}
    lines.append("| Row | GTT Before (MiB) | GTT Peak (MiB) | GTT Delta (MiB) | XDNA_Host Unevictable Delta (MiB) | UMA MemAvail Drop (MiB) | Retained Zero |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for row_id, ms in mem_summary.items():
        lines.append(
            f"| `{row_id}` | {_fmt_num(ms.get('gtt_used_before_mib'))} | "
            f"{_fmt_num(ms.get('gtt_used_peak_mib'))} | {_fmt_num(ms.get('gtt_used_delta_mib'))} | "
            f"{_fmt_num(ms.get('xdna_host_unevictable_delta_mib'))} | "
            f"{_fmt_num(ms.get('uma_mem_available_drop_mib'))} | `{ms.get('retained_zero_ok')}` |"
        )
    gtt_saved = comp.get("gtt_saved_vs_stock_default")
    if gtt_saved:
        lines.append("")
        lines.append(
            f"- **GTT Saved vs `before_stock_default`**: `{_fmt_num(gtt_saved.get('saved_mib'), ' MiB')}` "
            f"(`{_fmt_num(gtt_saved.get('saved_pct'), '%')}`)"
        )
    lines.append("")

    # 5. Multi-Turn KV-Cache Coherence & Thermal Delta
    lines.append("## Multi-Turn KV-Cache Coherence & Thermals")
    lines.append("")
    if kv_results:
        lines.append("| Mode | Status | Recall OK | Avg Prompt t/s | Avg Gen t/s | Wall (s) | Turn 2 Response |")
        lines.append("| --- | --- | :---: | ---: | ---: | ---: | --- |")
        for mode_id, kv in kv_results.items():
            resp2 = (kv.get("turn2_response") or "").replace("\n", " ").strip()
            if len(resp2) > 80:
                resp2 = resp2[:77] + "..."
            lines.append(
                f"| `{mode_id}` | `{kv.get('status')}` | `{kv.get('kv_recall_ok')}` | "
                f"{_fmt_num(kv.get('avg_prompt_tps'))} | {_fmt_num(kv.get('avg_generation_tps'))} | "
                f"{_fmt_num(kv.get('wall_sec'))} | `{resp2}` |"
            )
        kv_cmp = comp.get("kv_coherence") or {}
        lines.append("")
        lines.append(
            f"- **Greedy Parity**: `turn1_exact_match={kv_cmp.get('turn1_exact_match')}`, "
            f"`turn2_exact_match={kv_cmp.get('turn2_exact_match')}`"
        )
    else:
        lines.append("- `--check-kv` not requested for this run.")
    lines.append("")

    if thermals:
        tb = thermals.get("before") or {}
        ta = thermals.get("after") or {}
        td = thermals.get("delta") or {}
        lines.append("### Thermal Snapshot")
        lines.append("")
        lines.append("| Sensor | Before | After | Delta |")
        lines.append("| --- | ---: | ---: | ---: |")
        for label, key, unit in (
            ("CPU Tctl", "cpu_tctl_c", " °C"),
            ("iGPU edge", "igpu_edge_c", " °C"),
            ("iGPU PPT", "igpu_ppt_w", " W"),
            ("NVMe Composite", "nvme_composite_c", " °C"),
        ):
            lines.append(
                f"| {label} | {_fmt_num(tb.get(key), unit)} | {_fmt_num(ta.get(key), unit)} | {_fmt_num(td.get(key), unit)} |"
            )
        lines.append("")

    if gates:
        lines.append("## Gate Summary")
        lines.append("")
        for gname, gval in gates.items():
            lines.append(f"- `{gname}`: `{'PASS' if gval.get('ok') else 'FAIL'}`")
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_hybrid_eval.py",
        description="Run the ggml-xdna 4-row before-vs-after hybrid NPU+iGPU evaluation matrix.",
    )
    parser.add_argument("--model", default=None, help="path to .gguf model (required unless --dry-run)")
    parser.add_argument("--profile", choices=PROFILES, default="auto",
                        help="GGML_XDNA_PROFILE value (default: auto)")
    parser.add_argument("--ngl", type=int, default=DEFAULT_NGL,
                        help=f"GPU layers (-ngl) for every row (default: {DEFAULT_NGL})")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS,
                        help=f"llama-bench repetitions -r (default: {DEFAULT_REPS})")
    parser.add_argument("--prompt-sizes", default=DEFAULT_PROMPT_SIZES,
                        help=f"comma-separated prefill sizes -p (default: {DEFAULT_PROMPT_SIZES})")
    parser.add_argument("--gen-sizes", default=DEFAULT_GEN_SIZES,
                        help=f"comma-separated decode sizes -n (default: {DEFAULT_GEN_SIZES})")
    parser.add_argument("--ubatch", type=int, default=DEFAULT_UBATCH,
                        help=f"llama-bench -ub ubatch size (default: {DEFAULT_UBATCH})")
    parser.add_argument("--batch", type=int, default=DEFAULT_BATCH,
                        help=f"llama-bench -b batch size (default: {DEFAULT_BATCH})")
    parser.add_argument("--threads", type=int, default=None,
                        help="optional CPU threads -t")
    parser.add_argument("--plugin", default=DEFAULT_PLUGIN,
                        help=f"path to libggml-xdna.so (default: {DEFAULT_PLUGIN})")
    parser.add_argument("--llama-bench", default=DEFAULT_LLAMA_BENCH,
                        help=f"path to llama-bench (default: {DEFAULT_LLAMA_BENCH})")
    parser.add_argument("--llama-cli", default=DEFAULT_LLAMA_CLI,
                        help=f"path to llama-cli (default: {DEFAULT_LLAMA_CLI})")

    fm_group = parser.add_mutually_exclusive_group()
    fm_group.add_argument("--fast-math", dest="fast_math_flag", action="store_true", default=None,
                          help="force GGML_XDNA_FAST_MATH=1")
    fm_group.add_argument("--exact", dest="fast_math_flag", action="store_false",
                          help="force GGML_XDNA_FAST_MATH=0")

    parser.add_argument("--profile-dir", default=None,
                        help="optional GGML_XDNA_PROFILE_DIR override")
    parser.add_argument("--cooldown-sec", type=float, default=DEFAULT_COOLDOWN_SEC,
                        help=f"sleep seconds between benchmark rows (default: {DEFAULT_COOLDOWN_SEC})")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT,
                        help=f"per-subprocess timeout in seconds (default: {DEFAULT_TIMEOUT})")
    parser.add_argument("--skip-stock-default", action="store_true",
                        help="skip before_stock_default (e.g. if stock Vulkan_Host OOMs)")
    parser.add_argument("--skip-inert", action="store_true",
                        help="skip after_plugin_inert (G-DEV)")
    parser.add_argument("--check-kv", action="store_true",
                        help="run 2-turn KV-cache + greedy coherence check via llama-cli")
    parser.add_argument("--kv-max-tokens", type=int, default=DEFAULT_KV_MAX_TOKENS,
                        help=f"max tokens per turn in --check-kv (default: {DEFAULT_KV_MAX_TOKENS})")
    parser.add_argument("--dry-run", action="store_true",
                        help="print full JSON plan without launching llama-bench, llama-cli, or probing /dev/accel/accel0")
    parser.add_argument("--out", default=None, help="write JSON report to this path")
    parser.add_argument("--markdown-out", default=None, help="write Markdown report to this path")

    parser.add_argument("--gtt-used-path", default=_sb.DEFAULT_GTT_USED_PATH,
                        help=argparse.SUPPRESS)
    parser.add_argument("--meminfo-path", default=_sb.DEFAULT_MEMINFO_PATH,
                        help=argparse.SUPPRESS)
    parser.add_argument("--probe-interval", type=float, default=_sb.DEFAULT_PROBE_INTERVAL,
                        help=argparse.SUPPRESS)
    parser.add_argument("--no-memory-probe", action="store_true",
                        help="disable GTT/meminfo sampling")
    return parser


def _write_text_file(path_str: str, content: str) -> None:
    out_path = Path(path_str).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    print(f"wrote {out_path}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        _csv_ints(args.prompt_sizes)
        _csv_ints(args.gen_sizes)
    except ValueError as exc:
        parser.error(str(exc))

    if args.ngl < 0:
        parser.error("--ngl must be >= 0")
    if args.reps <= 0:
        parser.error("--reps must be > 0")
    if args.ubatch <= 0 or args.batch <= 0:
        parser.error("--ubatch and --batch must be > 0")
    if args.cooldown_sec < 0:
        parser.error("--cooldown-sec must be >= 0")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    if args.kv_max_tokens <= 0:
        parser.error("--kv-max-tokens must be > 0")
    if not args.dry_run and not args.model:
        parser.error("--model is required unless --dry-run is given")

    plan = build_eval_plan(args)
    stamp = collect_build_stamp(
        plugin_path=plan["config"]["plugin"],
        llama_bench=args.llama_bench,
        llama_cli=args.llama_cli,
        meminfo_path=args.meminfo_path,
        probe_device=not args.dry_run,
    )

    if args.dry_run:
        report: dict[str, Any] = dict(plan)
        report["build_stamp"] = stamp
        report["thermals_before"] = read_thermals()
        report["memory_probe"] = {
            "enabled": not args.no_memory_probe,
            "gtt_used": read_gtt_used(args.gtt_used_path),
            "meminfo": read_meminfo(path=args.meminfo_path),
        }
    else:
        thermals_before = read_thermals()
        bench_results: dict[str, dict[str, Any]] = {}
        kv_results: dict[str, dict[str, Any]] = {}

        for idx, entry in enumerate(plan["bench_plan"]):
            if idx > 0 and args.cooldown_sec > 0:
                time.sleep(args.cooldown_sec)
            bench_results[entry["id"]] = _run_bench_row(
                entry,
                timeout=float(args.timeout),
                gtt_path=args.gtt_used_path,
                meminfo_path=args.meminfo_path,
                probe_interval=args.probe_interval,
                monitor_memory=not args.no_memory_probe,
            )

        for entry in plan["kv_plan"]:
            if args.cooldown_sec > 0:
                time.sleep(args.cooldown_sec)
            kv_results[entry["id"]] = _run_kv_mode(
                entry,
                timeout=float(args.timeout),
                gtt_path=args.gtt_used_path,
                meminfo_path=args.meminfo_path,
                probe_interval=args.probe_interval,
                monitor_memory=not args.no_memory_probe,
            )

        thermals_after = read_thermals()
        comparison, gates = compute_comparison_and_gates(bench_results, kv_results)
        ok = compute_overall_ok(bench_results, gates)

        report = dict(plan)
        report["dry_run"] = False
        report["build_stamp"] = stamp
        report["thermals"] = {
            "before": thermals_before,
            "after": thermals_after,
            "delta": compute_thermal_delta(thermals_before, thermals_after),
        }
        report["bench_results"] = bench_results
        if kv_results:
            report["kv_results"] = kv_results
        report["comparison"] = comparison
        report["gates"] = gates
        report["ok"] = ok

    payload = json.dumps(report, indent=2, sort_keys=False)
    if args.out:
        _write_text_file(args.out, payload + "\n")
    if args.markdown_out:
        _write_text_file(args.markdown_out, format_markdown_report(report) + "\n")

    print(payload)
    if args.dry_run:
        return 0
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
