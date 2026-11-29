#!/usr/bin/env python3
"""Validate the JSON emitted by `./cohercer preflight --model <gguf> --json`.

Accepted exit codes of the preflight command: 0 (fits) and 2 (does not fit).
Any other code fails.  The JSON must parse, carry the schema
cohercer/moe-preflight/v1 and every required key with the expected type.
For this MoE model the report must be applicable and the exit code must match
the report's `fits` flag (0 <=> fits, 2 <=> does not fit).

Usage: check_preflight.py REPORT.json --rc EXIT_CODE
Exit codes: 0 = valid, 1 = invalid.
"""

from __future__ import annotations

import argparse
import json
import sys

SCHEMA = "cohercer/moe-preflight/v2"
REQUIRED = {
    "schema": str,
    "applicable": bool,
    "model_path": str,
    "architecture": str,
    "ctx": int,
    "kv_type": str,
    "ngl": int,
    "parallel": int,
    "block_count": int,
    "expert_layers": int,
    "weights_bytes": int,
    "expert_bytes": int,
    "kv": dict,
    "compute_margin_bytes": int,
    "ram_margin_bytes": int,
    "gtt_free_bytes": (int, type(None)),
    "mem_available_bytes": (int, type(None)),
    "rows": list,
    "selected_n": (int, type(None)),
    "best_effort_n": (int, type(None)),
    "fits": bool,
    "warnings": list,
}


def validate(text, rc):
    """Return a list of problems (empty when valid).  Pure function for unit tests."""
    problems = []
    if rc not in (0, 2):
        problems.append("preflight exit code %d not in (0, 2)" % rc)
    try:
        report = json.loads(text)
    except json.JSONDecodeError as exc:
        return problems + ["output is not JSON: %s" % exc]
    if not isinstance(report, dict):
        return problems + ["JSON top level is not an object"]
    for key, kind in REQUIRED.items():
        if key not in report:
            problems.append("missing key %r" % key)
            continue
        value = report[key]
        if isinstance(value, bool) and kind is int:
            problems.append("key %r has type bool, expected int" % key)
        elif not isinstance(value, kind):
            problems.append("key %r has type %s" % (key, type(value).__name__))
    if problems:
        return problems
    if report["schema"] != SCHEMA:
        problems.append("schema %r != %r" % (report["schema"], SCHEMA))
    if not report["applicable"]:
        problems.append("report not applicable: model was not detected as MoE")
    if report["expert_layers"] <= 0:
        problems.append("expert_layers must be > 0 for the Inkling MoE model")
    if rc == 0 and not report["fits"]:
        problems.append("exit 0 but fits is false")
    if rc == 2 and report["fits"]:
        problems.append("exit 2 but fits is true")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", help="file holding the preflight stdout")
    parser.add_argument("--rc", type=int, required=True, help="exit code of the preflight command")
    args = parser.parse_args(argv)
    try:
        with open(args.report, "r", encoding="utf-8") as handle:
            text = handle.read()
    except OSError as exc:
        print("FAIL: cannot read %s: %s" % (args.report, exc))
        return 1
    problems = validate(text, args.rc)
    if problems:
        print("PREFLIGHT JSON: FAIL")
        for item in problems:
            print("  - %s" % item)
        return 1
    report = json.loads(text)
    print("PREFLIGHT JSON: PASS (rc=%d, fits=%s, expert_layers=%d, selected_n=%s, schema=%s)"
          % (args.rc, report["fits"], report["expert_layers"], report["selected_n"], report["schema"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
