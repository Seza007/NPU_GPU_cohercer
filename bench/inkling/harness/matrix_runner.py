#!/usr/bin/env python3
"""Run the Inkling C2 test matrix (ggml-xdna/docs/review/C2-redteam-rebuttal.md).

Usage:
    ./run_matrix.sh --list
    ./run_matrix.sh --dry-run
    ./run_matrix.sh --only W3
    ./run_matrix.sh --only W3,V1-placement --verbose

Every matrix row is a named check in matrix.json.  A check declares:
  * the binary family (stock-inkling / vkscale / ggml-xdna),
  * one or more commands (argv or shell) and optional compare helpers,
  * a pass criterion (exit codes, required/forbidden regexes, minimum counts).
  * "status": "deferred" plus "reason" for rows that plan v2 defers.  Deferred
    rows are reported DEFERRED and never run; they are not failures.

Model rows (requires_model) run every process inside
`flock -w 7200 /tmp/inkling-model.lock`, and the MemAvailable >= 17 GiB check is
done by harness_guarded_run.sh INSIDE that lock, immediately before the
process starts.  This guard is cooperative: the lock only serialises harness
processes, and memory used by other programs after the check is not reserved
(see harness_guarded_run.sh).  W0 measures in-run pressure instead.  Commands with min_mem_available_gib get the same guard without
a lock.  A guard refusal is SKIP (exit 77), never FAIL.

Checks that touch the NPU are wrapped in `flock /tmp/ggml-xdna-npu.lock`.

Standard library only.  Exit codes: 0 = no failures (skips allowed unless
--strict-skips; deferred rows never count), 1 = at least one failure, 2 = usage error.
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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import harness_common as hc  # noqa: E402

HARNESS = hc.HARNESS
REPO = HARNESS.parents[2]
XDNA = REPO / "ggml-xdna"
HOME = Path.home()

MODEL_DEFAULT = str(HOME / "models" / "Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf")
MODEL_LOCK = hc.MODEL_LOCK
NPU_LOCK = hc.NPU_LOCK

PLACEHOLDERS = {
    "{REPO}": str(REPO),
    "{HARNESS}": str(HARNESS),
    "{XDNA}": str(XDNA),
    "{XDNA_BUILD}": str(XDNA / "build"),
    "{XDNA_BUILD_V3}": str(XDNA / "build-v3"),
    "{MODEL}": os.environ.get("INKLING_MODEL", MODEL_DEFAULT),
    "{INKLING_BIN}": str(HOME / "llama.cpp-inkling" / "build" / "bin"),
    "{VKSCALE_BIN}": str(HOME / "llama.cpp-vkscale" / "build" / "bin"),
    "{STOCK_BIN}": str(HOME / "llama.cpp" / "build" / "bin"),
    "{LLAMA_PPL}": str(HOME / "llama.cpp-inkling" / "build" / "bin" / "llama-perplexity"),
    "{VKSCALE_PPL}": str(HOME / "llama.cpp-vkscale" / "build" / "bin" / "llama-perplexity"),
    "{PY}": sys.executable or "python3",
}

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_SKIP = "SKIP"
STATUS_DEFERRED = "DEFERRED"
SKIP_RC = hc.SKIP_RC
UNSET_XDNA_ENV = ["GGML_BACKEND_PATH", "GGML_XDNA_MODE", "GGML_XDNA_PROFILE", "GGML_XDNA_FAST_MATH"]


def resolve_text(value, work_dir):
    if not isinstance(value, str):
        return value
    text = value
    for key, replacement in PLACEHOLDERS.items():
        text = text.replace(key, replacement)
    text = text.replace("{WORK}", work_dir)
    return os.path.expanduser(text)


def resolve_argv(argv, work_dir):
    return [resolve_text(str(part), work_dir) for part in argv]


def resolve_env(spec, work_dir):
    env = {}
    for key, value in (spec.get("env") or {}).items():
        env[key] = resolve_text(str(value), work_dir)
    for key in spec.get("unset_env") or []:
        env[key] = None
    return env


def model_file_check(row):
    if not row.get("requires_model"):
        return True, ""
    model = Path(resolve_text("{MODEL}", "<work>"))
    if not model.is_file():
        return False, "model not found: %s" % model
    return True, ""


def first_program(cmd, work_dir):
    if "argv" in cmd and cmd["argv"]:
        return resolve_argv(cmd["argv"], work_dir)[0]
    return None


def preflight_binaries(row, work_dir):
    programs = []
    for cmd in row.get("commands", []):
        program = first_program(cmd, work_dir)
        if program:
            programs.append(program)
    for compare in row.get("compares", []):
        helper = resolve_text(compare.get("helper", ""), work_dir)
        if helper:
            programs.append(str(HARNESS / helper))
        for run in compare.get("runs", []):
            if run.get("argv"):
                programs.append(resolve_argv(run["argv"], work_dir)[0])
    for extra in row.get("requires_binaries") or []:
        programs.append(resolve_text(extra, work_dir))

    for program in programs:
        if not program:
            continue
        if "/" not in program:
            if shutil.which(program) is None:
                return False, "program not found on PATH: %s" % program
            continue
        if not (os.path.isfile(program) and os.access(program, os.X_OK)):
            return False, "missing executable: %s" % program
    return True, ""


def wrap_command(argv, row, cmd_min_gib=0):
    """Return the real argv for one process.

    Order, outermost first: model flock, NPU flock, memory guard, process.  The
    guard therefore reads MemAvailable only after every lock is held.
    """
    gib = float(cmd_min_gib or 0)
    if row.get("requires_model"):
        gib = max(gib, float(hc.MODEL_MIN_GIB))
    wrapped = list(argv)
    if gib:
        wrapped = [str(hc.GUARD), "%g" % gib, "--"] + wrapped
    if row.get("requires_npu_lock"):
        wrapped = ["flock", "-w", "7200", NPU_LOCK] + wrapped
    if row.get("requires_model"):
        wrapped = ["flock", "-w", "7200", MODEL_LOCK] + wrapped
    return wrapped


def guard_reason(result):
    for line in (result.get("stderr") or "").splitlines():
        if line.startswith("GUARD SKIP:"):
            return line[len("GUARD SKIP:"):].strip()
    return "command returned %d (skip convention)" % SKIP_RC


def run_one(cmd, row, work_dir, timeout_scale, verbose):
    label = cmd.get("label", "?")
    accept = [int(code) for code in cmd.get("accept_rc", [0])]
    base = {
        "label": label,
        "allow_fail": bool(cmd.get("allow_fail")),
        "accept_rc": accept,
    }

    def finished(rc, out, err, elapsed, timed_out):
        return dict(base, rc=rc, stdout=out, stderr=err, elapsed=elapsed, timed_out=timed_out)

    if "argv" in cmd:
        argv = resolve_argv(cmd["argv"], work_dir)
    elif "shell" in cmd:
        argv = ["bash", "-lc", resolve_text(cmd["shell"], work_dir)]
    else:
        return finished(127, "", "command has neither argv nor shell", 0.0, False)

    cwd = resolve_text(cmd.get("cwd", "{REPO}"), work_dir)
    env = resolve_env(cmd, work_dir)
    if row.get("requires_model"):
        env.setdefault("INKLING_MATRIX_LOCK_HELD", "1")
    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key, value in env.items():
        if value is None:
            child_env.pop(key, None)
        else:
            child_env[key] = value
    timeout = float(cmd.get("timeout_sec", row.get("timeout_sec", 1800))) * timeout_scale
    wrapped = wrap_command(argv, row, cmd.get("min_mem_available_gib", 0))

    print("  $ %s" % " ".join(wrapped))
    started = time.time()
    try:
        proc = subprocess.run(
            wrapped,
            cwd=cwd,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        result = finished(proc.returncode, proc.stdout, proc.stderr, time.time() - started, False)
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout or ""
        err = exc.stderr or ""
        if isinstance(out, bytes):
            out = out.decode("utf-8", "replace")
        if isinstance(err, bytes):
            err = err.decode("utf-8", "replace")
        result = finished(124, out, err, time.time() - started, True)
    except OSError as exc:
        result = finished(127, "", str(exc), time.time() - started, False)

    if verbose:
        print(result["stdout"], end="")
        print(result["stderr"], end="", file=sys.stderr)
    print("    -> rc=%d in %.1fs" % (result["rc"], result["elapsed"]))
    return result


def evaluate_pass(pass_spec, results):
    failures = []
    if pass_spec.get("exit_zero", True):
        for result in results:
            if result["rc"] in result.get("accept_rc", [0]) or result.get("allow_fail"):
                continue
            suffix = " (timeout)" if result["timed_out"] else ""
            failures.append("%s exited rc=%d%s" % (result["label"], result["rc"], suffix))
    combined = "\n".join(
        (result.get("stdout") or "") + "\n" + (result.get("stderr") or "")
        for result in results
    )
    for pattern in pass_spec.get("all", []):
        if not re.search(pattern, combined, re.MULTILINE):
            failures.append("missing required pattern /%s/" % pattern)
    for pattern in pass_spec.get("none", []):
        if re.search(pattern, combined, re.MULTILINE):
            failures.append("forbidden pattern matched /%s/" % pattern)
    for item in pass_spec.get("at_least", []):
        pattern = item.get("pattern", "")
        need = int(item.get("count", 1))
        got = len(re.findall(pattern, combined, re.MULTILINE))
        if got < need:
            failures.append("pattern /%s/ found %d time(s), need %d" % (pattern, got, need))
    return failures, combined


def run_compare(compare, row, work_dir, timeout_scale, verbose):
    label = compare.get("label", compare.get("helper", "compare"))
    helper = HARNESS / resolve_text(compare["helper"], work_dir)
    logits = compare.get("logits_file")
    spec = {
        "title": compare.get("title", label),
        "mode": compare.get("mode"),
        "work_dir": work_dir,
        "timeout": float(compare.get("timeout", row.get("timeout_sec", 3600))) * timeout_scale,
        "gate": compare.get("gate") or {},
        "pairs": compare.get("pairs") or [],
        "logits_file": resolve_text(logits, work_dir) if logits else None,
        "runs": [],
    }
    for run in compare.get("runs", []):
        entry = {
            "label": run["label"],
            "argv": resolve_argv(run["argv"], work_dir),
            "env": resolve_env(run, work_dir),
            "cwd": resolve_text(run.get("cwd", "{REPO}"), work_dir),
            "timeout": float(run.get("timeout", row.get("timeout_sec", 3600))) * timeout_scale,
        }
        spec["runs"].append(entry)

    spec_path = os.path.join(work_dir, "%s.json" % re.sub(r"[^A-Za-z0-9_.-]+", "_", label))
    with open(spec_path, "w", encoding="utf-8") as handle:
        json.dump(spec, handle, indent=2)
        handle.write("\n")

    argv = [sys.executable, str(helper), "--spec", spec_path]
    if verbose:
        argv.append("--verbose")
    wrapped = wrap_command(argv, row)
    child_env = dict(os.environ)
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    if row.get("requires_model"):
        child_env["INKLING_MATRIX_LOCK_HELD"] = "1"
    compare_timeout = float(spec["timeout"]) * max(1, len(spec["runs"])) + 120.0

    print("  [compare:%s] %s" % (label, " ".join(wrapped)))
    started = time.time()
    try:
        proc = subprocess.run(
            wrapped,
            cwd=str(REPO),
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=compare_timeout,
        )
        output = proc.stdout
        rc = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        rc = 124
        timed_out = True
    except OSError as exc:
        output = str(exc)
        rc = 127
        timed_out = False

    print(output.rstrip())
    print("    -> compare rc=%d in %.1fs" % (rc, time.time() - started))
    return {
        "label": label,
        "rc": rc,
        "timed_out": timed_out,
        "output": output,
        "elapsed": time.time() - started,
    }


def selected(row, args):
    tokens = []
    for chunk in args.only.split(",") if args.only else []:
        if chunk.strip():
            tokens.append(chunk.strip().lower())
    items = []
    for chunk in args.item.split(",") if args.item else []:
        if chunk.strip():
            items.append(chunk.strip().lower())
    if args.skip_heavy and row.get("heavy"):
        return False
    if items and str(row.get("item", "")).lower() not in items:
        return False
    if tokens:
        row_id = str(row.get("id", "")).lower()
        row_item = str(row.get("item", "")).lower()
        for token in tokens:
            if row_id == token or row_id.startswith(token) or row_item == token:
                return True
        return False
    return True


def describe_pass(pass_spec):
    parts = []
    if pass_spec.get("exit_zero", True):
        parts.append("exit==0")
    for pattern in pass_spec.get("all", []):
        parts.append("all=/%s/" % pattern)
    for pattern in pass_spec.get("none", []):
        parts.append("none=/%s/" % pattern)
    for item in pass_spec.get("at_least", []):
        parts.append("count(/%s/)>=%s" % (item.get("pattern"), item.get("count", 1)))
    return "; ".join(parts) or "no explicit criterion"


def dry_run(rows, work_dir):
    print("DRY RUN: %d selected check(s); nothing will be executed." % len(rows))
    for row in rows:
        print("")
        print("== %s  [%s]  binary=%s  model=%s  npu-lock=%s%s%s" % (
            row.get("id"),
            row.get("item", "?"),
            row.get("binary", "?"),
            "yes" if row.get("requires_model") else "no",
            "yes" if row.get("requires_npu_lock") else "no",
            "  heavy=yes" if row.get("heavy") else "",
            "  STATUS=DEFERRED" if row.get("status") == "deferred" else "",
        ))
        print("   %s" % row.get("name", ""))
        if row.get("status") == "deferred":
            print("   deferred:    %s" % row.get("reason", "no reason given"))
        if row.get("requires_model"):
            print("   model guard: flock -w 7200 %s, then harness_guarded_run.sh 17 (MemAvailable read after lock)" % MODEL_LOCK)
        if row.get("requires_npu_lock"):
            print("   npu guard:   flock -w 7200 %s" % NPU_LOCK)
        for binary in row.get("requires_binaries") or []:
            print("   requires:    %s" % resolve_text(binary, work_dir))
        for index, cmd in enumerate(row.get("commands", []), 1):
            label = cmd.get("label", "cmd%d" % index)
            if "argv" in cmd:
                argv = resolve_argv(cmd["argv"], work_dir)
                print("   cmd[%d] %s: %s" % (index, label, " ".join(argv)))
            else:
                print("   cmd[%d] %s (shell): %s" % (
                    index, label, resolve_text(cmd.get("shell", ""), work_dir)))
            if cmd.get("min_mem_available_gib"):
                print("           memory guard: MemAvailable >= %s GiB (else SKIP)" % cmd["min_mem_available_gib"])
            if cmd.get("accept_rc"):
                print("           accepted rc: %s" % cmd["accept_rc"])
            if cmd.get("allow_fail"):
                print("           (failure allowed)")
        for index, compare in enumerate(row.get("compares", []), 1):
            print("   compare[%d] %s: helper=%s pairs=%s" % (
                index,
                compare.get("label", "?"),
                compare.get("helper"),
                compare.get("pairs"),
            ))
            for run in compare.get("runs", []):
                print("           run %s: %s" % (
                    run.get("label"), " ".join(resolve_argv(run["argv"], work_dir))))
        print("   pass: %s" % describe_pass(row.get("pass") or {}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix", default=str(HARNESS / "matrix.json"),
                        help="matrix JSON (default: %(default)s)")
    parser.add_argument("--list", action="store_true", help="list checks and exit")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running")
    parser.add_argument("--only", default=None,
                        help="comma-separated check ids/prefixes or items (e.g. W3,V1)")
    parser.add_argument("--item", default=None, help="comma-separated matrix items (e.g. W3,V1)")
    parser.add_argument("--skip-model", "--no-model", dest="skip_model", action="store_true",
                        help="skip every check that loads the Inkling model")
    parser.add_argument("--skip-heavy", action="store_true", help="skip checks tagged heavy")
    parser.add_argument("--strict-skips", action="store_true",
                        help="treat SKIP as failure (CI gate mode); DEFERRED is never a failure")
    parser.add_argument("--timeout-scale", type=float, default=1.0,
                        help="multiply every per-command timeout (default: 1.0)")
    parser.add_argument("--verbose", action="store_true", help="stream command output")
    parser.add_argument("--json-out", default=None, help="write a machine-readable result file")
    args = parser.parse_args(argv)

    matrix_path = os.path.abspath(os.path.expanduser(args.matrix))
    try:
        with open(matrix_path, "r", encoding="utf-8") as handle:
            matrix = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        print("ERROR: cannot load matrix %s: %s" % (matrix_path, exc), file=sys.stderr)
        return 2

    rows = [row for row in matrix.get("checks", []) if selected(row, args)]
    if not rows:
        print("ERROR: no checks selected", file=sys.stderr)
        return 2

    if args.list:
        print("%-24s %-8s %-16s %-6s %-9s %s" % ("id", "item", "binary", "model", "status", "name"))
        for row in rows:
            print("%-24s %-8s %-16s %-6s %-9s %s" % (
                row.get("id"),
                row.get("item", "?"),
                row.get("binary", "?"),
                "yes" if row.get("requires_model") else "no",
                "DEFERRED" if row.get("status") == "deferred" else "active",
                row.get("name", ""),
            ))
        return 0

    if args.dry_run:
        dry_run(rows, "<work>")
        return 0

    work_dir = tempfile.mkdtemp(prefix="inkling-matrix-")
    print("work dir: %s" % work_dir)
    print("matrix:   %s" % matrix_path)
    print("")

    results = []
    for row in rows:
        print("-" * 78)
        print("[%s] %s  (%s)" % (row.get("id"), row.get("name", ""), row.get("binary", "?")))
        print("-" * 78)
        started = time.time()

        if row.get("status") == "deferred":
            reason = row.get("reason") or "deferred"
            print("DEFERRED: %s" % reason)
            results.append({"id": row.get("id"), "item": row.get("item"),
                            "status": STATUS_DEFERRED, "reason": reason, "elapsed": 0.0})
            print("")
            continue

        if args.skip_model and row.get("requires_model"):
            reason = "--skip-model requested"
            print("SKIP: %s" % reason)
            results.append({"id": row.get("id"), "item": row.get("item"),
                            "status": STATUS_SKIP, "reason": reason, "elapsed": 0.0})
            print("")
            continue

        ok, reason = model_file_check(row)
        if not ok:
            print("SKIP: %s" % reason)
            results.append({"id": row.get("id"), "item": row.get("item"),
                            "status": STATUS_SKIP, "reason": reason,
                            "elapsed": time.time() - started})
            print("")
            continue

        ok, reason = preflight_binaries(row, work_dir)
        if not ok:
            print("SKIP: %s" % reason)
            results.append({"id": row.get("id"), "item": row.get("item"),
                            "status": STATUS_SKIP, "reason": reason,
                            "elapsed": time.time() - started})
            print("")
            continue

        if row.get("requires_model"):
            print("model guard: flock -w 7200 %s; memory check runs inside it before each process" % MODEL_LOCK)

        command_results = []
        skip_reason = None
        for cmd in row.get("commands", []):
            result = run_one(cmd, row, work_dir, args.timeout_scale, args.verbose)
            command_results.append(result)
            if result["rc"] == SKIP_RC and not result["timed_out"]:
                skip_reason = "%s: %s" % (result["label"], guard_reason(result))
                break

        compare_results = []
        failures = []
        if skip_reason is None:
            for compare in row.get("compares", []):
                result = run_compare(compare, row, work_dir, args.timeout_scale, args.verbose)
                compare_results.append(result)
                if result["rc"] == SKIP_RC:
                    skip_reason = "compare %s skipped" % result["label"]
                    break
                if result["rc"] != 0:
                    failures.append("compare %s failed (rc=%d)" % (result["label"], result["rc"]))

        combined = ""
        if skip_reason is None:
            pass_failures, combined = evaluate_pass(row.get("pass") or {}, command_results)
            failures.extend(pass_failures)
        else:
            for result in command_results:
                if result["rc"] == SKIP_RC and not result["timed_out"]:
                    continue
                if result["rc"] in result.get("accept_rc", [0]) or result.get("allow_fail"):
                    continue
                failures.append("%s exited rc=%d" % (result["label"], result["rc"]))

        elapsed = time.time() - started
        if failures:
            status = STATUS_FAIL
            reason = ""
            print("RESULT: FAIL")
            for item in failures:
                print("  - %s" % item)
            if not args.verbose:
                tail = "\n".join(combined.splitlines()[-20:])
                if tail:
                    print("  last output:")
                    for line in tail.splitlines():
                        print("    " + line)
        elif skip_reason:
            status = STATUS_SKIP
            reason = skip_reason
            print("RESULT: SKIP (%s)" % skip_reason)
        else:
            status = STATUS_PASS
            reason = ""
            print("RESULT: PASS")

        results.append({
            "id": row.get("id"),
            "item": row.get("item"),
            "status": status,
            "reason": reason,
            "elapsed": elapsed,
            "commands": [
                dict(
                    {"label": item["label"], "rc": item["rc"], "elapsed": item["elapsed"],
                     "timed_out": item["timed_out"]},
                    **({"output_tail": "\n".join(
                        ((item.get("stdout") or "") + "\n" + (item.get("stderr") or "")).splitlines()[-30:])}
                       if item["rc"] not in item.get("accept_rc", [0]) else {}),
                )
                for item in command_results
            ],
            "compares": [
                {"label": item["label"], "rc": item["rc"], "elapsed": item["elapsed"]}
                for item in compare_results
            ],
            "failures": failures,
        })
        print("")

    passed = [item for item in results if item["status"] == STATUS_PASS]
    failed = [item for item in results if item["status"] == STATUS_FAIL]
    skipped = [item for item in results if item["status"] == STATUS_SKIP]
    deferred = [item for item in results if item["status"] == STATUS_DEFERRED]

    print("=" * 78)
    print("SUMMARY: %d passed, %d failed, %d skipped, %d deferred (%d selected)"
          % (len(passed), len(failed), len(skipped), len(deferred), len(results)))
    for item in failed:
        print("  FAIL     %-24s %s" % (item["id"], "; ".join(item.get("failures") or [])))
    for item in skipped:
        print("  SKIP     %-24s %s" % (item["id"], item.get("reason", "")))
    for item in deferred:
        print("  DEFERRED %-24s %s" % (item["id"], item.get("reason", "")))
    print("=" * 78)

    if args.json_out:
        payload = {
            "matrix": matrix_path,
            "work_dir": work_dir,
            "results": results,
            "summary": {
                "passed": len(passed),
                "failed": len(failed),
                "skipped": len(skipped),
                "deferred": len(deferred),
            },
        }
        out_path = os.path.abspath(os.path.expanduser(args.json_out))
        parent = os.path.dirname(out_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        print("wrote %s" % out_path)

    if failed:
        return 1
    if args.strict_skips and skipped:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
