#!/usr/bin/env python3
"""Validate the JSON reports produced by the W8 benchmark scripts (fail closed).

Checks:
  * run_stock_baselines.py report:   "ok" == true
  * run_e2e_benchmarks.py report:    "ok" == true and every gate ok
  * run_soak_test.py report:         "ok" == true and every gate ok
  * candidate pp512 and tg128 must be present AND strictly beat the best stock
    row for the same shape.  A missing stock row, missing candidate row or
    missing report is a FAIL, never a pass by default.

Exit codes: 0 = pass, 1 = fail (including missing reports or rows).
"""

from __future__ import annotations

import argparse
import json
import os
import sys


def load(path):
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None


def gates_ok(report):
    gates = report.get("gates") or {}
    if not isinstance(gates, dict):
        return False, ["gates is not an object"]
    if not gates:
        return False, ["report has no gates"]
    problems = []
    for name, gate in gates.items():
        if isinstance(gate, dict) and gate.get("ok") is False:
            detail = gate.get("reason") or gate.get("detail") or "failed"
            problems.append("%s: %s" % (name, detail))
        elif isinstance(gate, dict) and gate.get("ok") is not True:
            problems.append("%s: missing ok flag" % name)
    return not problems, problems


def row_value(rows, n_prompt, n_gen):
    for row in rows or []:
        try:
            if int(row.get("n_prompt", -1)) == n_prompt and int(row.get("n_gen", -1)) == n_gen:
                return float(row.get("avg_ts"))
        except (TypeError, ValueError):
            continue
    return None


def collect_results(report):
    results = report.get("results") or {}
    if not isinstance(results, dict):
        return {}
    collected = {}
    for key, value in results.items():
        if isinstance(value, dict) and isinstance(value.get("rows"), list):
            collected[key] = value
    return collected


def evaluate(stock, e2e, soak, min_ratio=1.0):
    """Return (failures, lines).  Pure function for unit tests."""
    failures = []
    lines = []
    for name, payload in (("stock", stock), ("e2e", e2e), ("soak", soak)):
        if payload is None:
            failures.append("%s report missing or invalid" % name)
            continue
        if payload.get("ok") is not True:
            failures.append("%s report ok != true" % name)
        ok, problems = gates_ok(payload)
        if not ok:
            failures.extend("%s gate %s" % (name, item) for item in problems)
    if failures and (stock is None or e2e is None or soak is None):
        return failures, lines

    results = collect_results(e2e)
    stock_rows = {
        key: value.get("rows") or []
        for key, value in results.items()
        if key.startswith("i-") or "stock" in key
    }
    candidate_key = None
    for key in results:
        lowered = key.lower()
        if "mode2a" in lowered or ("accel" in lowered and "stock" not in lowered):
            candidate_key = key
            break
    candidate_rows = (results.get(candidate_key) or {}).get("rows") or [] if candidate_key else []

    if not stock_rows:
        failures.append("no stock baseline rows found in e2e report")
    if candidate_key is None or not candidate_rows:
        failures.append("no candidate (accel/mode2a) rows found in e2e report")
    if failures:
        return failures, lines

    for label, n_prompt, n_gen in (("pp512", 512, 0), ("tg128", 0, 128)):
        cand = row_value(candidate_rows, n_prompt, n_gen)
        best_key = None
        best = None
        for key, rows in stock_rows.items():
            value = row_value(rows, n_prompt, n_gen)
            if value is not None and (best is None or value > best):
                best = value
                best_key = key
        if cand is None or best is None:
            failures.append("%s: missing candidate or stock row" % label)
            lines.append("%s: candidate=%r best_stock=%r -> FAIL (missing row)" % (label, cand, best))
            continue
        ratio = cand / best if best else float("inf")
        passed = ratio > min_ratio
        lines.append(
            "%s: candidate(%s)=%.4f t/s best_stock(%s)=%.4f t/s ratio=%.4f -> %s"
            % (label, candidate_key, cand, best_key, best, ratio, "PASS" if passed else "FAIL")
        )
        if not passed:
            failures.append("%s does not strictly beat best stock baseline" % label)
    return failures, lines


def evaluate_stock_only(stock):
    """Gate for the non-NPU stock baseline report alone (fail closed).

    Needs: ok == true, every gate ok, at least one results entry with rows, and
    numeric avg_ts > 0 for the pp512 and tg128 shapes.
    """
    failures = []
    if stock is None:
        return ["stock report missing or invalid"], []
    if stock.get("ok") is not True:
        failures.append("stock report ok != true")
    ok, problems = gates_ok(stock) if stock.get("gates") else (True, [])
    if not ok:
        failures.extend("stock gate %s" % item for item in problems)
    results = collect_results(stock)
    if not results:
        failures.append("stock report has no results with rows")
    lines = []
    for label, n_prompt, n_gen in (("pp512", 512, 0), ("tg128", 0, 128)):
        found = None
        for key, value in results.items():
            found = row_value(value.get("rows"), n_prompt, n_gen)
            if found is not None:
                lines.append("%s: stock(%s)=%.4f t/s" % (label, key, found))
                break
        if found is None or found <= 0:
            failures.append("%s: no positive stock row" % label)
    return failures, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stock", required=True)
    parser.add_argument("--e2e", default=None)
    parser.add_argument("--soak", default=None)
    parser.add_argument(
        "--stock-only",
        action="store_true",
        help="validate only the non-NPU stock baseline report (no candidate, no e2e/soak)",
    )
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=1.0,
        help="candidate/stock ratio required (strictly greater than by default)",
    )
    args = parser.parse_args(argv)

    stock = load(args.stock)
    if args.stock_only:
        failures, lines = evaluate_stock_only(stock)
        for line in lines:
            print(line)
        if failures:
            print("STOCK BASELINE: FAIL")
            for item in failures:
                print("  - %s" % item)
            return 1
        print("STOCK BASELINE: PASS")
        return 0

    if not args.e2e or not args.soak:
        parser.error("--e2e and --soak are required unless --stock-only is given")
    e2e = load(args.e2e)
    soak = load(args.soak)
    print("report ok flags: stock=%r e2e=%r soak=%r"
          % (stock and stock.get("ok"), e2e and e2e.get("ok"), soak and soak.get("ok")))
    failures, lines = evaluate(stock, e2e, soak, args.min_ratio)
    for line in lines:
        print(line)
    if failures:
        print("SPEED GATE: FAIL")
        for item in failures:
            print("  - %s" % item)
        return 1
    print("SPEED GATE: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
