#!/usr/bin/env python3
"""Perplexity and KL-divergence gates for llama-perplexity runs.

Modes (spec["mode"]):

  quality  Reference run (runs[0]) saves logits with --save-all-logits.
           Candidate run (runs[1]) reads them with --kl-divergence.  Gates
           (plan G-K3, ggml-xdna/docs/inkling2_npu_plan_v2.md):
             Mean KLD            <= gate.max_mean_kld   (default 0.003)
             PPL(Q)/PPL(base)-1  <= gate.max_dppl_pct/100 (default +0.3 %)
             Same top p (top-1)  >= gate.min_top1_pct  (default 98.5)
           The PPL ratio is never used as a KLD substitute.

  ppl      Both runs report "Final estimate: PPL".  Gate: |relative change|
           <= gate.max_rel_pct.  Informational only; not a quality gate.

Parsing is strict: each value must appear exactly once in the run output and be
finite and in range; otherwise the run fails with "malformed output".

If a llama-perplexity binary is missing the run is SKIP (exit 77), not PASS.

Exit codes: 0 = pass, 1 = fail, 77 = skipped (model/memory guard, missing binary).
"""

from __future__ import annotations

import argparse
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_common as hc  # noqa: E402

NUM = r"([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)"
PPL_FINAL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*" + NUM)
KLD_RE = re.compile(r"Mean\s+KLD:\s*" + NUM)
RATIO_RE = re.compile(r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*" + NUM)
TOP1_RE = re.compile(r"Same top p:\s*" + NUM)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def unique_value(regex, text, name):
    """Return (value, error).  Exactly one finite match is required."""
    matches = regex.findall(text or "")
    if len(matches) != 1:
        return None, "%s: expected exactly one match, found %d" % (name, len(matches))
    try:
        value = float(matches[0])
    except ValueError:
        return None, "%s: unparseable value %r" % (name, matches[0])
    if not math.isfinite(value):
        return None, "%s: non-finite value %r" % (name, matches[0])
    return value, ""


def parse_ppl(text):
    return unique_value(PPL_FINAL_RE, text, "PPL")


def parse_quality(text):
    """Return (dict, errors) with mean_kld, dppl_pct and top1_pct."""
    errors = []
    kld, err = unique_value(KLD_RE, text, "Mean KLD")
    if err:
        errors.append(err)
    ratio, err = unique_value(RATIO_RE, text, "Mean PPL(Q)/PPL(base)")
    if err:
        errors.append(err)
    top1, err = unique_value(TOP1_RE, text, "Same top p")
    if err:
        errors.append(err)
    if errors:
        return None, errors
    if kld < 0:
        errors.append("Mean KLD negative: %r" % kld)
    if ratio <= 0:
        errors.append("PPL ratio not positive: %r" % ratio)
    if not 0.0 <= top1 <= 100.0:
        errors.append("Same top p out of range: %r" % top1)
    if errors:
        return None, errors
    return {"mean_kld": kld, "dppl_pct": (ratio - 1.0) * 100.0, "top1_pct": top1}, []


def quality_gates(values, gate):
    max_kld = float(gate.get("max_mean_kld", 0.003))
    max_dppl = float(gate.get("max_dppl_pct", 0.3))
    min_top1 = float(gate.get("min_top1_pct", 98.5))
    checks = [
        ("Mean KLD", values["mean_kld"] <= max_kld, "%.6f <= %.6f" % (values["mean_kld"], max_kld)),
        ("dPPL %", values["dppl_pct"] <= max_dppl, "%+.4f%% <= %+.4f%%" % (values["dppl_pct"], max_dppl)),
        ("Same top p", values["top1_pct"] >= min_top1, "%.3f%% >= %.3f%%" % (values["top1_pct"], min_top1)),
    ]
    failures = ["%s outside gate (%s)" % (name, detail) for name, ok, detail in checks if not ok]
    return checks, failures


def build_argv(run, mode, index, logits_file):
    argv = list(run["argv"])
    if mode != "quality":
        return argv
    if index == 0:
        if "--save-all-logits" not in argv:
            argv.extend(["--save-all-logits", logits_file])
    else:
        if "--kl-divergence" not in argv:
            argv.append("--kl-divergence")
        if "--kl-divergence-base" not in argv:
            argv.extend(["--kl-divergence-base", logits_file])
    return argv


def main(argv=None):
    args = parse_args(argv)
    spec = hc.load_json(args.spec)
    mode = (spec.get("mode") or "ppl").lower()
    if mode not in ("ppl", "quality"):
        print("FAIL: unknown mode %r" % mode)
        return 1
    gate = spec.get("gate") or {}
    timeout = float(spec.get("timeout", 3600.0))
    work_dir = spec.get("work_dir") or os.getcwd()
    os.makedirs(work_dir, exist_ok=True)
    logits_file = spec.get("logits_file") or os.path.join(work_dir, "quality-base.logits")

    runs = spec.get("runs", [])
    if len(runs) < 2:
        print("FAIL: need at least two runs (reference, candidate)")
        return 1
    for run in runs:
        binary = run["argv"][0]
        if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
            return hc.print_skip("missing llama-perplexity binary: %s" % binary)

    handle, ok, reason = hc.acquire_model_lock()
    if not ok:
        return hc.print_skip(reason)

    hc.print_header("Perplexity (%s): %s" % (mode, spec.get("title", "reference vs candidate")))
    failures = []
    parsed = {}
    for index, run in enumerate(runs):
        label = run["label"]
        ok, guard_reason = hc.model_guard()
        if not ok:
            return hc.print_skip("%s: %s" % (label, guard_reason))
        argv_run = build_argv(run, mode, index, logits_file)
        print("running [%s] (%s): %s" % (label, guard_reason, hc.shell_join(argv_run)))
        result = hc.run_capture(
            argv_run,
            env=run.get("env"),
            cwd=run.get("cwd"),
            timeout=float(run.get("timeout", timeout)),
        )
        combined = (result.get("stdout") or "") + "\n" + (result.get("stderr") or "")
        if args.verbose:
            print(hc.tail(combined, 30))
        if result["timed_out"]:
            failures.append("%s timed out after %.0fs" % (label, result["elapsed"]))
            continue
        if result["rc"] != 0:
            failures.append("%s exited rc=%d" % (label, result["rc"]))
            continue
        if mode == "quality" and index == 0:
            # Reference: its PPL is informational; the gate needs only the logits.
            value, err = parse_ppl(combined)
            print("  reference PPL: %s" % (("%.6f" % value) if not err else "not reported (%s)" % err))
            parsed[label] = {"logits": logits_file}
            continue
        if mode == "quality":
            values, errors = parse_quality(combined)
            if errors:
                failures.append("%s: malformed output: %s" % (label, "; ".join(errors)))
                continue
            parsed[label] = values
            print("  Mean KLD=%.6f dPPL=%+.4f%% Same top p=%.3f%%"
                  % (values["mean_kld"], values["dppl_pct"], values["top1_pct"]))
        else:
            value, err = parse_ppl(combined)
            if err:
                failures.append("%s: malformed output: %s" % (label, err))
                continue
            parsed[label] = {"ppl": value}
            print("  PPL = %.6f" % value)

    summary = {"mode": mode, "gate": gate, "parsed": parsed, "failures": list(failures)}
    if mode == "quality" and not failures:
        cand = parsed.get(runs[1]["label"])
        checks, gate_failures = quality_gates(cand, gate)
        print("")
        for name, ok_check, detail in checks:
            print("[%s] %s: %s" % ("PASS" if ok_check else "FAIL", name, detail))
        failures.extend(gate_failures)
    elif mode == "ppl" and not failures:
        ref_value = parsed[runs[0]["label"]]["ppl"]
        cand_value = parsed[runs[1]["label"]]["ppl"]
        rel_pct = (cand_value - ref_value) / ref_value * 100.0
        threshold = float(gate.get("max_rel_pct", 0.5))
        passed = abs(rel_pct) <= threshold
        print("[%s] PPL %.6f -> %.6f (%+.4f%%, gate |%%| <= %.4f)"
              % ("PASS" if passed else "FAIL", ref_value, cand_value, rel_pct, threshold))
        if not passed:
            failures.append("PPL change outside gate")

    summary["failures"] = failures
    summary["passed"] = not failures
    if args.json_out:
        hc.write_json(args.json_out, summary)

    print("%s COMPARE: %s" % (mode.upper(), "PASS" if not failures else "FAIL"))
    for item in failures:
        print("  - %s" % item)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
