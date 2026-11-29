#!/usr/bin/env python3
"""Greedy transcript comparison for two llama-cli runs.

The runner passes a JSON spec with the runs and the pairs to compare.  Each run
is executed under the memory guard; generated text is read from stdout only.

Gate fields (spec["gate"]):
  require_exact   bool, default False.  True: transcripts must be identical.
  min_match/of    word-unit proxy used when require_exact is False.
  expected_pairs  int.  The number of compared pairs must equal this.

This is a TRANSCRIPT match, not a token-ID match.  llama-cli exposes
detokenised text, not token IDs, so two different token sequences that detokenise
to the same text compare equal here.  The word-unit proxy is only a transcript
similarity measure; exact text equality is the strongest claim made.  Empty
generations always fail.

Exit codes: 0 = pass, 1 = fail, 77 = skipped (model preflight / memory guard).
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_common as hc  # noqa: E402


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON comparison spec")
    parser.add_argument("--json-out", default=None, help="write result JSON here")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def evaluate_pairs(spec, results):
    """Return (summary_pairs, failures) for the transcripts in results.

    Pure function (no I/O) so the gate logic can be unit-tested.
    """
    gate = spec.get("gate") or {}
    min_match = int(gate.get("min_match", 63))
    of_tokens = int(gate.get("of", 64))
    require_exact = bool(gate.get("require_exact", False))
    expected_pairs = gate.get("expected_pairs")
    failures = []
    pairs_out = []

    pairs = spec.get("pairs") or []
    if not pairs:
        failures.append("no pairs to compare")
    if expected_pairs is not None and len(pairs) != int(expected_pairs):
        failures.append("expected %d pair(s), spec has %d" % (int(expected_pairs), len(pairs)))

    for pair in pairs:
        if len(pair) != 2:
            failures.append("invalid pair %r" % (pair,))
            continue
        ref_label, cand_label = pair
        if ref_label not in results or cand_label not in results:
            failures.append("pair references unknown run %r / %r" % (ref_label, cand_label))
            continue
        ref_text = results[ref_label]["text"]
        cand_text = results[cand_label]["text"]
        if not ref_text.strip() or not cand_text.strip():
            failures.append("%s vs %s: empty generation" % (ref_label, cand_label))
            continue
        diff = hc.compare_texts(ref_text, cand_text)
        early_stop = diff["total"] < of_tokens
        if require_exact or early_stop:
            passed = diff["exact"]
        else:
            passed = diff["matched"] >= min_match
        if not passed:
            failures.append(
                "%s vs %s: %s (matched %d/%d word-units, first diff word %s)"
                % (
                    ref_label,
                    cand_label,
                    "transcripts differ" if require_exact or early_stop else "below min_match",
                    diff["matched"],
                    diff["total"],
                    diff["first_diff_word"],
                )
            )
        pairs_out.append({
            "reference": ref_label,
            "candidate": cand_label,
            "passed": passed,
            "diff": diff,
        })
    return pairs_out, failures


def main(argv=None):
    args = parse_args(argv)
    spec = hc.load_json(args.spec)
    gate = spec.get("gate") or {}
    timeout = float(spec.get("timeout", 1800.0))

    handle, ok, reason = hc.acquire_model_lock()
    if not ok:
        return hc.print_skip(reason)

    hc.print_header("Greedy transcript match: %s" % spec.get("title", "reference vs candidate"))
    print("gate: %s" % gate)
    print("")

    results = {}
    failures = []
    for run in spec.get("runs", []):
        label = run["label"]
        ok, guard_reason = hc.model_guard()
        if not ok:
            return hc.print_skip("%s: %s" % (label, guard_reason))
        print("running [%s] (%s): %s" % (label, guard_reason, hc.shell_join(run["argv"])))
        result = hc.run_capture(
            run["argv"],
            env=run.get("env"),
            cwd=run.get("cwd"),
            timeout=float(run.get("timeout", timeout)),
        )
        text = hc.generation_text(result)
        results[label] = {"result": result, "text": text}
        status = "rc=%d" % result["rc"]
        if result["timed_out"]:
            status = "TIMEOUT"
        print("  %s, %.1fs, %d chars" % (status, result["elapsed"], len(text)))
        if args.verbose:
            print(hc.tail(text, 20))
        if result["rc"] != 0 or result["timed_out"]:
            failures.append(
                "%s exited rc=%d%s"
                % (label, result["rc"], " (timeout)" if result["timed_out"] else "")
            )

    pairs_out, pair_failures = evaluate_pairs(spec, results)
    failures.extend(pair_failures)

    for item in pairs_out:
        diff = item["diff"]
        print("")
        print("[%s] %s vs %s" % ("PASS" if item["passed"] else "FAIL", item["reference"], item["candidate"]))
        print(
            "  exact=%s word-units matched=%d/%d (%.2f%%) char_ratio=%.5f"
            % (
                "yes" if diff["exact"] else "no",
                diff["matched"],
                diff["total"],
                100.0 * diff["word_ratio"],
                diff["char_ratio"],
            )
        )
        if diff["first_diff_word"] is not None:
            index = diff["first_diff_word"]
            ref_words = hc.word_tokens(results[item["reference"]]["text"])
            cand_words = hc.word_tokens(results[item["candidate"]]["text"])
            ref_word = ref_words[index] if index < len(ref_words) else "<end>"
            cand_word = cand_words[index] if index < len(cand_words) else "<end>"
            print("  first divergence at word %d: %r != %r" % (index, ref_word, cand_word))
        if diff["diff"] and args.verbose:
            for line in diff["diff"]:
                print("    " + line)

    summary = {
        "gate": gate,
        "pairs": pairs_out,
        "failures": failures,
        "passed": not failures,
    }
    if args.json_out:
        hc.write_json(args.json_out, summary)

    print("")
    print("GREEDY MATCH: %s" % ("PASS" if not failures else "FAIL"))
    for item in failures:
        print("  - %s" % item)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
