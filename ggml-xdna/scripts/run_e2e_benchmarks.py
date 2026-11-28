#!/usr/bin/env python3
"""M3 `G-E2E` / `G-K3` evaluation runner for ggml-xdna.

    plan:   plan_ggml_xdna.md  (R-7, M3 gates G-E2E / G-K3)
    review: drafts/carbon_reviews_opus.md  3.4 (GTT savings are part of G-E2E)

`G-E2E` compares Mode 2a against the three mandatory stock baselines:

    i-default            -ngl <ngl>                          (Vulkan_Host + op-offload)
    i-no-host            -ngl <ngl> --no-host <1>            (CPU_REPACK)
    i-no-host-no-repack  -ngl <ngl> --no-host <1> --no-repack
    v-mode2a-accel       GGML_XDNA_MODE=accel -ngl <fit>     (NPU prefill, CPU decode)

and requires, for `pp512` / `tg128` / `mem_info_gtt_used`:

    pp512  >= 1.8x i-no-host
    pp512  >= 1.2x i-default AND >= 1.2x i-no-host-no-repack
    tg128  within +-3% of i-default  AND  >= 0.90x i-no-host
    peak GTT delta <= i-default's peak GTT delta

`G-K3` is a two-pass `llama-perplexity` run (`-ngl 0`, ACCEL): pass 1 saves base
logits, pass 2 replays them with `--kl-divergence` and must show

    mean KLD <= 0.003, dppl <= +0.3%, top-1 agreement >= 98.5%

The plan also covers the remaining zero-fork deployment shapes so the whole
matrix is validated by one runner:

    Mode 1   --device Vulkan0,XDNA0 -ngl <N> -ts <a>,<b>
    Mode 3a  llama-cli -md <draft> -devd XDNA0          (speculative draft)
    Mode 3b  llama-mtmd-cli ... MTMD_BACKEND_DEVICE=XDNA0 (zero-patch ViT)
    Exp. A1  -ot blk\\.\\d+\\.ffn_(gate|up|down)\\.weight=XDNA_Host -ts 0,1

Stdlib only. `--dry-run` prints and validates the exact command matrix; live
execution only happens when `-m <model.gguf>` is supplied. `--dry-run` never
needs a GGUF file, a plugin, or the hardware.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# Reuse the single source of truth for bench parsing + memory accounting.
import run_stock_baselines as baselines  # noqa: E402

SCHEMA = "ggml-xdna/e2e-benchmarks/v1"

DEFAULT_BIN_DIR = os.path.expanduser("~/llama.cpp/build/bin")
DEFAULT_LLAMA_BENCH = os.path.join(DEFAULT_BIN_DIR, "llama-bench")
DEFAULT_LLAMA_CLI = os.path.join(DEFAULT_BIN_DIR, "llama-cli")
DEFAULT_LLAMA_PERPLEXITY = os.path.join(DEFAULT_BIN_DIR, "llama-perplexity")
DEFAULT_LLAMA_MTMD = os.path.join(DEFAULT_BIN_DIR, "llama-mtmd-cli")

DEFAULT_NGL = 20
DEFAULT_FIT_NGL = 99
DEFAULT_PP = 512
DEFAULT_TG = 128
DEFAULT_MODE1_SPLIT = "75,25"
DEFAULT_TS_A1 = "0,1"
DEFAULT_DEVICES_MODE1 = "Vulkan0,XDNA0"
DEFAULT_CHUNKS = 40

# Experiment A1: keep dev_layer(il) on Vulkan0 while FFN weights land in XDNA_Host.
A1_OT_PATTERN = r"blk\.\d+\.ffn_(gate|up|down)\.weight=XDNA_Host"

# --- G-E2E thresholds (plan M3 / review 3.4) -------------------------------
GATE_E2E_PP512_VS_NO_HOST = 1.8
GATE_E2E_PP512_VS_DEFAULT = 1.2
GATE_E2E_PP512_VS_NO_HOST_NO_REPACK = 1.2
GATE_E2E_TG128_VS_DEFAULT_TOL = 0.03
GATE_E2E_TG128_VS_NO_HOST = 0.90
GATE_E2E_REQUIRE_GTT_DROP = True

# --- G-K3 thresholds (plan M3) ---------------------------------------------
GATE_K3_MEAN_KLD = 0.003
GATE_K3_DPPL = 0.003
GATE_K3_TOP1 = 0.985

# Entry roles.
ROLE_STOCK = "stock"
ROLE_MODE2A = "mode2a"
ROLE_MODE1 = "mode1"
ROLE_MODE3_DRAFT = "mode3-draft"
ROLE_MODE3_MTMD = "mode3-mtmd"
ROLE_A1 = "a1"
ROLE_K3_BASE = "gk3-base"
ROLE_K3_CANDIDATE = "gk3-candidate"


class PlanValidationError(ValueError):
    """The generated command matrix does not satisfy the plan contract."""


def _bench_argv(llama_bench: str, model: str, ngl: int, extra: list[str]) -> list[str]:
    return [
        llama_bench,
        "-m", model,
        "-ngl", str(ngl),
        *extra,
        "-p", str(DEFAULT_PP),
        "-n", str(DEFAULT_TG),
        "-o", "json",
    ]


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
def build_plan(model: str | None,
               plugin: str | None,
               llama_bench: str = DEFAULT_LLAMA_BENCH,
               llama_cli: str = DEFAULT_LLAMA_CLI,
               llama_perplexity: str = DEFAULT_LLAMA_PERPLEXITY,
               llama_mtmd: str | None = DEFAULT_LLAMA_MTMD,
               ngl: int = DEFAULT_NGL,
               fit_ngl: int | None = None,
               mode1_ngl: int | None = None,
               mode1_split: str = DEFAULT_MODE1_SPLIT,
               devices: str = DEFAULT_DEVICES_MODE1,
               draft_model: str | None = None,
               mmproj: str | None = None,
               image: str | None = None,
               a1_pattern: str = A1_OT_PATTERN,
               a1_split: str = DEFAULT_TS_A1,
               chunks: int = DEFAULT_CHUNKS,
               kld_base_logits: str | None = None) -> dict:
    """Builds the full G-E2E / G-K3 command matrix without touching hardware."""
    model_arg = model if model else "<model.gguf>"
    plugin_abs = os.path.abspath(plugin) if plugin else "<libggml-xdna.so>"
    draft_arg = draft_model if draft_model else "<draft.gguf>"
    ngl = ngl
    fit_ngl = fit_ngl if fit_ngl is not None else ngl
    mode1_ngl = mode1_ngl if mode1_ngl is not None else ngl

    accel_env = {"GGML_BACKEND_PATH": plugin_abs, "GGML_XDNA_MODE": "accel"}
    entries: list[dict] = []

    # --- stock baselines ---------------------------------------------------
    entries.append({
        "id": baselines.BASELINE_DEFAULT,
        "role": ROLE_STOCK,
        "description": "stock Vulkan_Host + op-offload",
        "argv": _bench_argv(llama_bench, model_arg, ngl, []),
        "env": {},
        "gate": "G-E2E",
        "notes": ["no plugin env: pure stock reference"],
    })
    entries.append({
        "id": baselines.BASELINE_NO_HOST,
        "role": ROLE_STOCK,
        "description": "CPU_REPACK host layers (--no-host 1)",
        "argv": _bench_argv(llama_bench, model_arg, ngl, ["--no-host", "1"]),
        "env": {},
        "gate": "G-E2E",
        "notes": ["pinned ece963f dialect: --no-host takes 0|1"],
    })
    entries.append({
        "id": baselines.BASELINE_NO_HOST_NO_REPACK,
        "role": ROLE_STOCK,
        "description": "plain CPU buffer + op-offload (--no-host 1 --no-repack)",
        "argv": _bench_argv(
            llama_bench, model_arg, ngl, ["--no-host", "1", "--no-repack"],
        ),
        "env": {},
        "gate": "G-E2E",
        "notes": [],
    })

    # --- Mode 2a: the primary zero-fork win --------------------------------
    entries.append({
        "id": "v-mode2a-accel",
        "role": ROLE_MODE2A,
        "description": "Mode 2a: NPU prefill over XDNA_Host, CPU in-place decode",
        "argv": _bench_argv(llama_bench, model_arg, fit_ngl, []),
        "env": dict(accel_env),
        "gate": "G-E2E",
        "notes": ["never list XDNA0 in --device when GGML_XDNA_MODE=accel (R-1)"],
    })

    # --- Mode 1: exclusive layer split -------------------------------------
    entries.append({
        "id": "v-mode1-layer-split",
        "role": ROLE_MODE1,
        "description": "Mode 1: IGPU + HAX exclusive layer split across Vulkan0/XDNA0",
        "argv": _bench_argv(
            llama_bench, model_arg, mode1_ngl,
            ["--device", devices, "-ts", mode1_split],
        ),
        "env": {"GGML_BACKEND_PATH": plugin_abs},
        "gate": "G-DEV-extended",
        "notes": ["-ngl <N> -ts <a>,<b> is a zero-fork deployment shape (R-7)"],
    })

    # --- Mode 3a: speculative draft on XDNA0 -------------------------------
    entries.append({
        "id": "v-mode3-draft",
        "role": ROLE_MODE3_DRAFT,
        "description": "Mode 3: speculative draft model resident on XDNA0",
        "argv": [
            llama_cli, "-m", model_arg, "-md", draft_arg,
            "-devd", "XDNA0", "-ngl", str(ngl),
            "-p", "hello", "-n", "16",
        ],
        "env": {"GGML_BACKEND_PATH": plugin_abs},
        "gate": "G-MODE3",
        "notes": ["-devd XDNA0 keeps the draft model off Vulkan0"],
    })

    # --- Mode 3b: zero-patch ViT via MTMD_BACKEND_DEVICE -------------------
    entries.append({
        "id": "v-mode3-mtmd-vit",
        "role": ROLE_MODE3_MTMD,
        "description": "Mode 3: zero-patch ViT/mmproj on XDNA0",
        "argv": [
            llama_mtmd or "<llama-mtmd-cli>", "-m", model_arg,
            "--mmproj", mmproj if mmproj else "<mmproj.gguf>",
            "--image", image if image else "<image.ppm>",
            "-ngl", str(ngl), "-p", "describe", "-n", "16",
        ],
        "env": {
            "GGML_BACKEND_PATH": plugin_abs,
            "MTMD_BACKEND_DEVICE": "XDNA0",
        },
        "gate": "G-MODE3",
        "notes": ["clip.cpp:189-195 already honours MTMD_BACKEND_DEVICE (zero patch)"],
    })

    # --- Experiment A1: FFN split pinned to Vulkan0 dev_layer -------------
    entries.append({
        "id": "v-exp-a1-ffn-split",
        "role": ROLE_A1,
        "description": "Experiment A1: FFN weights in XDNA_Host, dev_layer stays on Vulkan0",
        "argv": _bench_argv(
            llama_bench, model_arg, mode1_ngl,
            ["--device", devices, "-ot", a1_pattern, "-ts", a1_split],
        ),
        "env": {"GGML_BACKEND_PATH": plugin_abs},
        "gate": "G-A1",
        "notes": ["explicit -ts 0,1 is required so dev_layer(il) stays on Vulkan0 (R-7)"],
    })

    # --- G-K3: quality via two-pass KL divergence --------------------------
    base_logits = kld_base_logits or "<base-logits.bin>"
    entries.append({
        "id": "gk3-save-base-logits",
        "role": ROLE_K3_BASE,
        "description": "G-K3 pass 1: stock -ngl 0 logits capture (reference distribution)",
        "argv": [
            llama_perplexity, "-m", model_arg,
            "-ngl", "0", "--chunks", str(chunks),
            "--save-all-logits", base_logits,
        ],
        "env": {},
        "gate": "G-K3",
        "notes": ["reference logits; must be produced by the unmodified build"],
    })
    entries.append({
        "id": "gk3-candidate-kld",
        "role": ROLE_K3_CANDIDATE,
        "description": "G-K3 pass 2: ACCEL -ngl 0 perplexity vs saved base logits",
        "argv": [
            llama_perplexity, "-m", model_arg,
            "-ngl", "0", "--chunks", str(chunks),
            "--kl-divergence", "--kl-divergence-base", base_logits,
        ],
        "env": dict(accel_env),
        "gate": "G-K3",
        "notes": [
            "-ngl 0 + ACCEL still routes MUL_MAT host layers to XDNA0 (R-6)",
            "mean KLD <= 0.003, dppl <= +0.3%, top-1 >= 98.5%",
        ],
    })

    warnings: list[str] = []
    if plugin:
        if not os.path.isfile(plugin_abs):
            warnings.append(f"--plugin does not exist on disk: {plugin_abs}")
    else:
        warnings.append("--plugin not given: Mode 2a/1/3/A1 rows use a placeholder path")
    if not draft_model:
        warnings.append("--draft-model not given: Mode 3 draft row uses <draft.gguf>")
    if not mmproj:
        warnings.append("--mmproj not given: Mode 3 ViT row uses <mmproj.gguf>")

    return {
        "schema": SCHEMA,
        "dry_run": True,
        "config": {
            "model": model,
            "plugin": plugin_abs if plugin else None,
            "llama_bench": llama_bench,
            "llama_cli": llama_cli,
            "llama_perplexity": llama_perplexity,
            "llama_mtmd": llama_mtmd,
            "ngl": ngl,
            "fit_ngl": fit_ngl,
            "mode1_ngl": mode1_ngl,
            "mode1_split": mode1_split,
            "devices": devices,
            "draft_model": draft_model,
            "mmproj": mmproj,
            "a1_pattern": a1_pattern,
            "a1_split": a1_split,
            "chunks": chunks,
            "pp": DEFAULT_PP,
            "tg": DEFAULT_TG,
            "thresholds": {
                "pp512_vs_no_host": GATE_E2E_PP512_VS_NO_HOST,
                "pp512_vs_default": GATE_E2E_PP512_VS_DEFAULT,
                "pp512_vs_no_host_no_repack": GATE_E2E_PP512_VS_NO_HOST_NO_REPACK,
                "tg128_vs_default_tol": GATE_E2E_TG128_VS_DEFAULT_TOL,
                "tg128_vs_no_host": GATE_E2E_TG128_VS_NO_HOST,
                "mean_kld": GATE_K3_MEAN_KLD,
                "dppl": GATE_K3_DPPL,
                "top1": GATE_K3_TOP1,
            },
        },
        "plan": entries,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Plan validation (used by --dry-run and the unit tests)
# ---------------------------------------------------------------------------
def _has_sequence(argv: list[str], sequence: list[str]) -> bool:
    if len(sequence) == 0 or len(sequence) > len(argv):
        return False
    for start in range(len(argv) - len(sequence) + 1):
        if argv[start:start + len(sequence)] == sequence:
            return True
    return False


def validate_plan(plan: dict) -> list[str]:
    """Asserts the plan encodes every required mode; returns problem strings."""
    problems: list[str] = []
    rows = {entry["id"]: entry for entry in plan["plan"]}

    required_ids = {
        "i-default", "i-no-host", "i-no-host-no-repack", "v-mode2a-accel",
        "v-mode1-layer-split", "v-mode3-draft", "v-mode3-mtmd-vit",
        "v-exp-a1-ffn-split", "gk3-save-base-logits", "gk3-candidate-kld",
    }
    for required in sorted(required_ids):
        if required not in rows:
            problems.append(f"missing required row: {required}")
    if problems:
        return problems

    # Mode 2a
    mode2a = rows["v-mode2a-accel"]
    if mode2a["env"].get("GGML_XDNA_MODE") != "accel":
        problems.append("v-mode2a-accel must set GGML_XDNA_MODE=accel")
    if any(token in mode2a["argv"] for token in ("--device", "-ts")):
        problems.append("Mode 2a must not pass --device/-ts (R-1: never list XDNA0 in ACCEL)")

    # Stock baselines must stay env-free.
    for stock_id in ("i-default", "i-no-host", "i-no-host-no-repack"):
        if rows[stock_id]["env"]:
            problems.append(f"{stock_id} must not carry plugin env")
    if not _has_sequence(rows["i-no-host"]["argv"], ["--no-host", "1"]):
        problems.append("i-no-host must pass --no-host 1 (pinned dialect)")
    if not _has_sequence(rows["i-no-host-no-repack"]["argv"], ["--no-host", "1", "--no-repack"]):
        problems.append("i-no-host-no-repack must pass --no-host 1 --no-repack")

    # Mode 1
    mode1 = rows["v-mode1-layer-split"]
    if not _has_sequence(mode1["argv"], ["--device", plan["config"]["devices"]]):
        problems.append("Mode 1 must pass --device Vulkan0,XDNA0")
    if "-ts" not in mode1["argv"]:
        problems.append("Mode 1 must pass -ts <a>,<b>")
    if not _has_sequence(mode1["argv"], ["-ngl", str(plan["config"]["mode1_ngl"])]):
        problems.append("Mode 1 must pass an explicit -ngl <N>")

    # Mode 3 draft
    if not _has_sequence(rows["v-mode3-draft"]["argv"], ["-devd", "XDNA0"]):
        problems.append("Mode 3 draft must pass -devd XDNA0")
    if "-md" not in rows["v-mode3-draft"]["argv"]:
        problems.append("Mode 3 draft must name a draft model with -md")

    # Mode 3 ViT
    if rows["v-mode3-mtmd-vit"]["env"].get("MTMD_BACKEND_DEVICE") != "XDNA0":
        problems.append("Mode 3 ViT must set MTMD_BACKEND_DEVICE=XDNA0")

    # Experiment A1
    a1 = rows["v-exp-a1-ffn-split"]
    if not _has_sequence(a1["argv"], ["-ot", plan["config"]["a1_pattern"]]):
        problems.append("A1 must pass -ot with the FFN weight pattern")
    if not _has_sequence(a1["argv"], ["-ts", "0,1"]):
        problems.append("A1 must pass an explicit -ts 0,1")

    # G-K3
    cand = rows["gk3-candidate-kld"]
    if "--kl-divergence" not in cand["argv"]:
        problems.append("G-K3 candidate must pass --kl-divergence")
    if "--kl-divergence-base" not in cand["argv"]:
        problems.append("G-K3 candidate must pass --kl-divergence-base")
    if not _has_sequence(cand["argv"], ["-ngl", "0"]):
        problems.append("G-K3 candidate must run with -ngl 0")
    if cand["env"].get("GGML_XDNA_MODE") != "accel":
        problems.append("G-K3 candidate must run in ACCEL mode")
    if "--save-all-logits" not in rows["gk3-save-base-logits"]["argv"]:
        problems.append("G-K3 base pass must pass --save-all-logits")

    return problems


# ---------------------------------------------------------------------------
# Parsers
# ---------------------------------------------------------------------------
_MEAN_KLD_RE = re.compile(r"Mean\s+KLD:\s*([-+0-9.eE]+)")
_TOP1_RE = re.compile(r"Same top p:\s*([-+0-9.eE]+)")
_FINAL_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([-+0-9.eE]+)")
# KLD mode skips the NLL accumulation, so it prints the PPL ratio, not PPL.
_PPL_RATIO_RE = re.compile(r"Mean\s+PPL\(Q\)/PPL\(base\)\s*:\s*([-+0-9.eE]+)")


def parse_kld_report(text: str) -> dict:
    """Extracts mean KLD, top-1 agreement and PPL info from llama-perplexity.

    A `--kl-divergence` pass prints `Mean PPL(Q)/PPL(base)` instead of a final
    PPL (the NLL path is bypassed), so `ppl_ratio` is the authoritative dppl
    source for the candidate. `ppl` is only populated for plain passes.
    """
    if not isinstance(text, str) or not text.strip():
        raise baselines.BenchParseError("empty llama-perplexity output")

    def last_float(pattern: str) -> float | None:
        matches = pattern.findall(text)
        return float(matches[-1]) if matches else None

    mean_kld = last_float(_MEAN_KLD_RE)
    if mean_kld is None:
        raise baselines.BenchParseError("no 'Mean KLD' line in llama-perplexity output")

    top1_pct = last_float(_TOP1_RE)
    return {
        "mean_kld": mean_kld,
        "same_top_p_pct": top1_pct,
        "top1_ratio": (top1_pct / 100.0) if top1_pct is not None else None,
        "ppl": last_float(_FINAL_PPL_RE),
        "ppl_ratio": last_float(_PPL_RATIO_RE),
    }


# ---------------------------------------------------------------------------
# Gate evaluation
# ---------------------------------------------------------------------------
def _rel(after: float, before: float):
    if before == 0:
        return None
    return (after - before) / before


def evaluate_g_e2e(stock_rows: dict[str, list[dict]], mode2a_rows: list[dict],
                   stock_memory: dict[str, dict] | None = None,
                   mode2a_memory: dict | None = None,
                   require_gtt_drop: bool = GATE_E2E_REQUIRE_GTT_DROP) -> dict:
    """G-E2E: Mode 2a vs the three stock baselines (plan M3, review 3.4).

    `pp512` thresholds are multiplicity-aware: 1.8x against i-no-host, 1.2x
    against i-default and i-no-host-no-repack. `tg128` must land in a +-3% band
    around i-default and stay above 0.90x i-no-host. Peak GTT growth must not
    exceed i-default's.
    """
    cand = baselines.index_by_shape(mode2a_rows)
    stock = {name: baselines.index_by_shape(rows) for name, rows in stock_rows.items()}

    prefill = "pp512"
    decode = "tg128"
    checks: list[dict] = []
    missing: list[str] = []

    cand_prefill = cand.get(prefill)
    cand_decode = cand.get(decode)

    if cand_prefill is None or cand_decode is None:
        for shape in (prefill, decode):
            if shape not in cand:
                missing.append(shape)

    def add_check(label: str, value, threshold, passed, kind: str):
        checks.append({
            "check": label,
            "kind": kind,
            "value": value,
            "threshold": threshold,
            "ok": bool(passed),
        })

    # pp512 >= 1.8x i-no-host
    base_nh = stock.get("i-no-host", {}).get(prefill)
    if cand_prefill and base_nh and base_nh["avg_ts"]:
        ratio = cand_prefill["avg_ts"] / base_nh["avg_ts"]
        add_check("pp512_speedup_vs_i-no-host", ratio, GATE_E2E_PP512_VS_NO_HOST,
                  ratio >= GATE_E2E_PP512_VS_NO_HOST, "prefill")
    else:
        missing.append("i-no-host:pp512")

    # pp512 >= 1.2x i-default AND i-no-host-no-repack
    for stock_id, threshold in (
        ("i-default", GATE_E2E_PP512_VS_DEFAULT),
        ("i-no-host-no-repack", GATE_E2E_PP512_VS_NO_HOST_NO_REPACK),
    ):
        base = stock.get(stock_id, {}).get(prefill)
        if cand_prefill and base and base["avg_ts"]:
            ratio = cand_prefill["avg_ts"] / base["avg_ts"]
            add_check(f"pp512_speedup_vs_{stock_id}", ratio, threshold,
                      ratio >= threshold, "prefill")
        else:
            missing.append(f"{stock_id}:pp512")

    # tg128 within +-3% of i-default
    base_default_decode = stock.get("i-default", {}).get(decode)
    if cand_decode and base_default_decode and base_default_decode["avg_ts"]:
        ratio = cand_decode["avg_ts"] / base_default_decode["avg_ts"]
        delta = ratio - 1.0
        add_check("tg128_ratio_vs_i-default", ratio, GATE_E2E_TG128_VS_DEFAULT_TOL,
                  abs(delta) <= GATE_E2E_TG128_VS_DEFAULT_TOL, "decode")
    else:
        missing.append("i-default:tg128")

    # tg128 >= 0.90x i-no-host
    base_nh_decode = stock.get("i-no-host", {}).get(decode)
    if cand_decode and base_nh_decode and base_nh_decode["avg_ts"]:
        ratio = cand_decode["avg_ts"] / base_nh_decode["avg_ts"]
        add_check("tg128_ratio_vs_i-no-host", ratio, GATE_E2E_TG128_VS_NO_HOST,
                  ratio >= GATE_E2E_TG128_VS_NO_HOST, "decode")
    else:
        missing.append("i-no-host:tg128")

    # GTT accounting
    memory = _compare_gtt(
        (stock_memory or {}).get("i-default"), mode2a_memory, require_gtt_drop,
    )
    if memory["evaluated"]:
        add_check("peak_gtt_delta_vs_i-default", memory["mode2a_delta"],
                  memory["baseline_delta"], memory["ok"], "memory")

    missing = sorted(set(missing))
    speed_ok = not missing and all(c["ok"] for c in checks)
    return {
        "gate": "G-E2E",
        "description": "Mode 2a pp512/tg128/GTT vs i-default, i-no-host, i-no-host-no-repack",
        "ok": speed_ok and (memory["ok"] if memory["evaluated"] else True),
        "checks": checks,
        "memory": memory,
        "missing": missing,
    }


def _compare_gtt(baseline_memory: dict | None, mode2a_memory: dict | None,
                 require_drop: bool) -> dict:
    def delta(memory):
        if not isinstance(memory, dict):
            return None
        gtt = memory.get("gtt_used") or {}
        return gtt.get("delta") if gtt.get("delta") is not None else gtt.get("retained")

    base_delta = delta(baseline_memory)
    cand_delta = delta(mode2a_memory)
    if base_delta is None or cand_delta is None:
        return {
            "evaluated": False, "ok": True, "required": require_drop,
            "reason": "mem_info_gtt_used unavailable; GTT comparison skipped",
            "baseline_delta": base_delta, "mode2a_delta": cand_delta,
        }
    ok = (cand_delta <= base_delta) if require_drop else True
    return {
        "evaluated": True, "ok": ok, "required": require_drop,
        "baseline_delta": base_delta, "mode2a_delta": cand_delta,
        "saved_bytes": base_delta - cand_delta,
    }


def evaluate_g_k3(base_report: dict, candidate_report: dict,
                  base_ppl: float | None = None) -> dict:
    """G-K3: mean KLD <= 0.003, dppl <= +0.3%, top-1 >= 98.5%.

    dppl comes from the KLD pass's `Mean PPL(Q)/PPL(base)` ratio when present
    (that pass prints no final PPL), otherwise from the two reported PPLs.
    """
    checks: list[dict] = []

    mean_kld = candidate_report.get("mean_kld")
    checks.append({
        "check": "mean_kld", "value": mean_kld, "threshold": GATE_K3_MEAN_KLD,
        "ok": mean_kld is not None and mean_kld <= GATE_K3_MEAN_KLD, "kind": "quality",
    })

    ppl_ratio = candidate_report.get("ppl_ratio")
    if ppl_ratio is not None:
        dppl = ppl_ratio - 1.0
    else:
        ref_ppl = base_ppl if base_ppl is not None else base_report.get("ppl")
        cand_ppl = candidate_report.get("ppl")
        dppl = _rel(cand_ppl, ref_ppl) if (ref_ppl and cand_ppl) else None
    checks.append({
        "check": "dppl", "value": dppl, "threshold": GATE_K3_DPPL,
        "ok": dppl is not None and dppl <= GATE_K3_DPPL, "kind": "quality",
    })

    top1 = candidate_report.get("top1_ratio")
    checks.append({
        "check": "top1_agreement", "value": top1, "threshold": GATE_K3_TOP1,
        "ok": top1 is not None and top1 >= GATE_K3_TOP1, "kind": "quality",
    })

    return {
        "gate": "G-K3",
        "description": "ACCEL -ngl 0 KL-divergence quality vs stock logits",
        "ok": all(c["ok"] for c in checks),
        "checks": checks,
        "base_ppl": base_ppl if base_ppl is not None else base_report.get("ppl"),
        "ppl_ratio": ppl_ratio,
    }


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
def _fmt(value, precision: int = 3) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{precision}f}"
    return str(value)


def render_markdown(report: dict) -> str:
    """Renders the JSON summary as a compact Markdown report.

    Byte counts are shown as MiB so GTT deltas read at the scale reviewers use.
    """
    lines: list[str] = ["# ggml-xdna `G-E2E` / `G-K3` report", ""]

    results = report.get("results") or {}
    lines += ["## Throughput (`t/s`)", "", "| row | pp512 | tg128 | peak GTT delta (MiB) |",
              "|---|---|---|---|"]
    for row_id, result in results.items():
        if result.get("status") != "ok":
            lines.append(f"| {row_id} | {result.get('status', 'n/a')} | n/a | n/a |")
            continue
        gtt = ((result.get("memory") or {}).get("gtt_used") or {}).get("delta")
        gtt_mib = f"{gtt / (1024 * 1024):.1f}" if isinstance(gtt, (int, float)) else "n/a"
        rows = result.get("rows")
        if isinstance(rows, list):
            by_shape = baselines.index_by_shape(rows)
            pp = by_shape.get("pp512", {}).get("avg_ts")
            tg = by_shape.get("tg128", {}).get("avg_ts")
            lines.append(f"| {row_id} | {_fmt(pp, 2)} | {_fmt(tg, 2)} | {gtt_mib} |")
        elif isinstance(rows, dict) and "mean_kld" in rows:
            # G-K3 divergence pass: one KLD summary, no per-shape bench rows.
            lines.append(
                f"| {row_id} | KLD {_fmt(rows.get('mean_kld'), 6)} | "
                f"top-1 {_fmt(rows.get('same_top_p_pct'), 3)}% | {gtt_mib} |"
            )
        elif isinstance(rows, dict) and "ppl" in rows:
            lines.append(f"| {row_id} | PPL {_fmt(rows.get('ppl'), 4)} | - | {gtt_mib} |")
        else:
            # Mode 3 llama-cli / mtmd rows are validated by exit code only.
            lines.append(f"| {row_id} | text (exit 0) | - | {gtt_mib} |")

    e2e = report.get("gates", {}).get("G-E2E")
    if e2e:
        lines += ["", f"## `G-E2E` verdict: {'PASS' if e2e.get('ok') else 'FAIL'}", "",
                  "| check | value | threshold | ok |", "|---|---|---|---|"]
        for check in e2e.get("checks", []):
            lines.append(
                f"| {check['check']} | {_fmt(check.get('value'))} | "
                f"{_fmt(check.get('threshold'))} | {'yes' if check['ok'] else 'NO'} |"
            )

    k3 = report.get("gates", {}).get("G-K3")
    if k3:
        lines += ["", f"## `G-K3` verdict: {'PASS' if k3.get('ok') else 'FAIL'}", "",
                  "| check | value | threshold | ok |", "|---|---|---|---|"]
        for check in k3.get("checks", []):
            lines.append(
                f"| {check['check']} | {_fmt(check.get('value'), 6)} | "
                f"{_fmt(check.get('threshold'), 6)} | {'yes' if check['ok'] else 'NO'} |"
            )

    if report.get("ok") is not None:
        lines += ["", f"**overall: {'PASS' if report['ok'] else 'FAIL'}**"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
def _run_entry(entry: dict, timeout: float, parse: str,
               probe_interval: float = baselines.DEFAULT_PROBE_INTERVAL,
               monitor_memory: bool = True) -> dict:
    """Runs one plan entry with memory sampling; `parse` is 'bench' or 'kld'."""
    argv = entry["argv"]
    env = dict(os.environ)
    env.update(entry["env"])
    monitor = baselines.MemoryMonitor(
        interval=probe_interval, enabled=monitor_memory,
    )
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
        except (OSError, subprocess.SubprocessError) as exc:
            return {"id": entry["id"], "status": "error", "error": str(exc),
                    "argv": argv, "memory": monitor.summary()}

        memory = monitor.summary()
        out_fh.seek(0)
        err_fh.seek(0)
        stdout = out_fh.read()
        stderr = err_fh.read()

    if timed_out:
        return {"id": entry["id"], "status": "timeout", "argv": argv,
                "memory": memory, "stderr_tail": (stderr or "")[-2000:]}
    if returncode != 0:
        return {"id": entry["id"], "status": "failed", "returncode": returncode,
                "argv": argv, "memory": memory, "stderr_tail": (stderr or "")[-2000:]}

    if parse == "raw":
        return {"id": entry["id"], "status": "ok", "argv": argv, "memory": memory,
                "rows": {"exit_code": 0}}
    try:
        if parse == "bench":
            payload = baselines.parse_llama_bench_json(stdout)
        elif parse == "ppl":
            payload = parse_ppl_report(stdout)
        else:
            payload = parse_kld_report(stdout)
    except baselines.BenchParseError as exc:
        return {"id": entry["id"], "status": "parse_error", "error": str(exc),
                "argv": argv, "memory": memory, "stderr_tail": (stderr or "")[-2000:]}
    return {"id": entry["id"], "status": "ok", "argv": argv, "memory": memory,
            "rows": payload}


def parse_ppl_report(text: str) -> dict:
    """Extracts the final PPL from a plain `llama-perplexity --save-all-logits` run.

    The base pass is a normal perplexity run (it only *writes* logits), so it
    prints `Final estimate: PPL = ...` and no KL-divergence block.
    """
    if not isinstance(text, str) or not text.strip():
        raise baselines.BenchParseError("empty llama-perplexity output")
    matches = _FINAL_PPL_RE.findall(text)
    if not matches:
        raise baselines.BenchParseError("no 'Final estimate: PPL' line in llama-perplexity output")
    return {"ppl": float(matches[-1])}


def _parse_kind(entry: dict) -> str:
    """Maps a row role to its output parser.

    Mode 3 draft/ViT rows run `llama-cli`/`llama-mtmd-cli`, whose text output is
    not machine-parsed; they pass on exit code alone.
    """
    if entry["role"] == ROLE_K3_CANDIDATE:
        return "kld"
    if entry["role"] == ROLE_K3_BASE:
        return "ppl"
    if entry["role"] in (ROLE_MODE3_DRAFT, ROLE_MODE3_MTMD):
        return "raw"
    return "bench"


def execute_plan(plan: dict, timeout: float,
                 probe_interval: float = baselines.DEFAULT_PROBE_INTERVAL,
                 monitor_memory: bool = True,
                 skip_k3: bool = False) -> dict:
    results: dict[str, dict] = {}
    for entry in plan["plan"]:
        if skip_k3 and entry["role"] in (ROLE_K3_BASE, ROLE_K3_CANDIDATE):
            continue
        results[entry["id"]] = _run_entry(
            entry, timeout, _parse_kind(entry),
            probe_interval=probe_interval, monitor_memory=monitor_memory,
        )

    gates: dict[str, dict] = {}
    stock_rows: dict[str, list[dict]] = {}
    stock_memory: dict[str, dict] = {}
    for stock_id in ("i-default", "i-no-host", "i-no-host-no-repack"):
        result = results.get(stock_id, {})
        if result.get("status") == "ok":
            stock_rows[stock_id] = result.get("rows", [])
            stock_memory[stock_id] = result.get("memory")

    mode2a = results.get("v-mode2a-accel", {})
    if mode2a.get("status") == "ok":
        gates["G-E2E"] = evaluate_g_e2e(
            stock_rows, mode2a.get("rows", []),
            stock_memory=stock_memory,
            mode2a_memory=mode2a.get("memory"),
        )

    base = results.get("gk3-save-base-logits", {})
    cand = results.get("gk3-candidate-kld", {})
    if base.get("status") == "ok" and cand.get("status") == "ok":
        gates["G-K3"] = evaluate_g_k3(base.get("rows", {}), cand.get("rows", {}))

    return {"results": results, "gates": gates}


def compute_overall_ok(results: dict, gates: dict) -> bool:
    if not results:
        return False
    if any(row.get("status") != "ok" for row in results.values()):
        return False
    if not gates:
        return False
    return all(gate.get("ok", False) for gate in gates.values())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_e2e_benchmarks.py",
        description="Run/validate the M3 G-E2E and G-K3 evaluation matrix (ggml-xdna R-7).",
    )
    parser.add_argument("-m", "--model", default=None,
                        help="path to a .gguf model (required unless --dry-run)")
    parser.add_argument("--plugin", default=None,
                        help="path to libggml-xdna.so (placeholder allowed under --dry-run)")
    parser.add_argument("--llama-bench", default=DEFAULT_LLAMA_BENCH)
    parser.add_argument("--llama-cli", default=DEFAULT_LLAMA_CLI)
    parser.add_argument("--llama-perplexity", default=DEFAULT_LLAMA_PERPLEXITY)
    parser.add_argument("--llama-mtmd", default=DEFAULT_LLAMA_MTMD)
    parser.add_argument("--ngl", type=int, default=DEFAULT_NGL,
                        help=f"layers for stock baselines (default: {DEFAULT_NGL})")
    parser.add_argument("--fit-ngl", type=int, default=None,
                        help="Mode 2a -ngl <fit> (default: same as --ngl)")
    parser.add_argument("--mode1-ngl", type=int, default=None,
                        help="Mode 1 / A1 -ngl <N> (default: same as --ngl)")
    parser.add_argument("--mode1-split", default=DEFAULT_MODE1_SPLIT,
                        help=f"Mode 1 -ts a,b (default: {DEFAULT_MODE1_SPLIT})")
    parser.add_argument("--devices", default=DEFAULT_DEVICES_MODE1,
                        help=f"--device list for Mode 1/A1 (default: {DEFAULT_DEVICES_MODE1})")
    parser.add_argument("--draft-model", default=None, help="Mode 3 speculative draft .gguf")
    parser.add_argument("--mmproj", default=None, help="Mode 3 ViT mmproj .gguf")
    parser.add_argument("--image", default=None, help="Mode 3 ViT input image")
    parser.add_argument("--a1-pattern", default=A1_OT_PATTERN,
                        help="Experiment A1 -ot tensor pattern")
    parser.add_argument("--a1-split", default=DEFAULT_TS_A1,
                        help=f"Experiment A1 -ts (default: {DEFAULT_TS_A1})")
    parser.add_argument("--chunks", type=int, default=DEFAULT_CHUNKS,
                        help=f"G-K3 perplexity chunks (default: {DEFAULT_CHUNKS})")
    parser.add_argument("--kld-base-logits", default=None,
                        help="path for the G-K3 base logits file")
    parser.add_argument("--skip-k3", action="store_true",
                        help="run only the throughput matrix (skip perplexity)")
    parser.add_argument("--dry-run", action="store_true",
                        help="print and validate the command matrix without running anything")
    parser.add_argument("--out", default=None, help="write the JSON summary to this path")
    parser.add_argument("--markdown-out", default=None, help="write the Markdown table to this path")
    parser.add_argument("--probe-interval", type=float,
                        default=baselines.DEFAULT_PROBE_INTERVAL,
                        help="memory sampling interval in seconds")
    parser.add_argument("--no-memory-probe", action="store_true",
                        help="disable GTT/meminfo sampling")
    parser.add_argument("--timeout", type=float, default=3600.0,
                        help="per-command timeout in seconds (default: 3600)")
    return parser


def _emit(report: dict, args: argparse.Namespace) -> None:
    payload = json.dumps(report, indent=2)
    markdown = render_markdown(report)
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
            handle.write(markdown)
        print(f"wrote {md_path}", file=sys.stderr)
    print(payload)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.dry_run and not args.model:
        parser.error("-m/--model is required unless --dry-run is given")
    if args.ngl < 0 or (args.fit_ngl is not None and args.fit_ngl < 0):
        parser.error("--ngl/--fit-ngl must be >= 0")
    if args.chunks <= 0:
        parser.error("--chunks must be > 0")

    plan = build_plan(
        model=args.model,
        plugin=args.plugin,
        llama_bench=args.llama_bench,
        llama_cli=args.llama_cli,
        llama_perplexity=args.llama_perplexity,
        llama_mtmd=args.llama_mtmd,
        ngl=args.ngl,
        fit_ngl=args.fit_ngl,
        mode1_ngl=args.mode1_ngl,
        mode1_split=args.mode1_split,
        devices=args.devices,
        draft_model=args.draft_model,
        mmproj=args.mmproj,
        image=args.image,
        a1_pattern=args.a1_pattern,
        a1_split=args.a1_split,
        chunks=args.chunks,
        kld_base_logits=args.kld_base_logits,
    )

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

    report = dict(plan)
    report["dry_run"] = False
    executed = execute_plan(
        plan, args.timeout,
        probe_interval=args.probe_interval,
        monitor_memory=not args.no_memory_probe,
        skip_k3=args.skip_k3,
    )
    report.update(executed)
    report["ok"] = compute_overall_ok(report["results"], report["gates"])
    _emit(report, args)
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
