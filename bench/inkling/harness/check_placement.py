#!/usr/bin/env python3
"""Check backend placement of MoE expert MUL_MAT_ID nodes from a ggml scheduler log.

Input is the stderr of a llama run with GGML_SCHED_DEBUG=2 (and --verbose, so
debug log lines are emitted).  At debug level 2 ggml prints one record per
graph node:

    node #136 (MUL_MAT_ID):    ffn_moe_gate_up-0 (  72K) [  CPU         ] use=2,c=1:

The bracketed field is the backend the scheduler assigned the node to.  The
backend name is truncated to 5 characters ("Vulkan0" prints as "Vulka").

Expected inventory.  The required (layer, op kind) set is read from the model
itself: the GGUF tensor names ``blk.<L>.ffn_{gate_up,gate,up,down}_exps.weight``
give the expert kinds each layer really has (Inkling mixes fused gate_up layers
with split gate/up layers, so no fixed kind list is correct).  Every expected
(layer, kind) must have at least one MUL_MAT_ID node, and every such node must
be on --expect.  Layers present in the model but absent from the log fail.

Completed run.  The log must end with the marker line written by the harness
wrapper after llama-cli exits:  ``HARNESS_RUN_COMPLETE rc=0``.  No marker, or a
non-zero rc, means a partial log and fails.

Usage:
  check_placement.py --log sched.log --expect Vulkan0 --gguf model.gguf [--layers 0-19]

Scope: this checks scheduler placement only.  It does not prove the scale
values or numerical output of the nodes (V0 and V1-transcript-match cover that).

Exit codes: 0 = all expected nodes on the expected backend, 1 = otherwise.
"""

from __future__ import annotations

import argparse
import collections
import os
import re
import struct
import sys

NODE_RE = re.compile(
    r"node\s+#\s*\d+\s+\(\s*(?P<op>[A-Z_0-9]+)\):\s+"
    r"(?P<name>\S+)\s+\([^)]*\)\s+\[\s*(?P<backend>\S+)\s"
)
EXPERT_NAME_RE = re.compile(r"^ffn_moe_(?P<kind>gate_up|gate|up|down)-(?P<layer>\d+)$")
GGUF_EXPERT_RE = re.compile(r"^blk\.(?P<layer>\d+)\.ffn_(?P<kind>gate_up|gate|up|down)_exps\.weight$")
COMPLETE_RE = re.compile(r"^HARNESS_RUN_COMPLETE rc=(?P<rc>-?\d+)\s*$", re.MULTILINE)
COMPLETE_MARKER = "HARNESS_RUN_COMPLETE"

# GGUF metadata value types (gguf.h).
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def parse_layers(text):
    """'0-19' -> [0..19]; '0,3,5' -> [0, 3, 5]."""
    layers = set()
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "-" in chunk:
            lo, hi = chunk.split("-", 1)
            layers.update(range(int(lo), int(hi) + 1))
        else:
            layers.add(int(chunk))
    return sorted(layers)


def read_gguf_tensor_names(path):
    """Return every tensor name in a GGUF file by reading the header only."""
    with open(path, "rb") as handle:
        def take(count):
            data = handle.read(count)
            if len(data) != count:
                raise ValueError("truncated GGUF header in %s" % path)
            return data

        def read_u(fmt):
            return struct.unpack("<" + fmt, take(struct.calcsize(fmt)))[0]

        def read_string():
            return take(read_u("Q")).decode("utf-8", "replace")

        def skip_value(vtype):
            if vtype in _GGUF_SCALARS:
                take(struct.calcsize(_GGUF_SCALARS[vtype]))
            elif vtype == 8:
                read_string()
            elif vtype == 9:
                elem = read_u("I")
                for _ in range(read_u("Q")):
                    skip_value(elem)
            else:
                raise ValueError("unknown GGUF metadata type %d" % vtype)

        if take(4) != b"GGUF":
            raise ValueError("not a GGUF file: %s" % path)
        version = read_u("I")
        if version not in (2, 3):
            raise ValueError("unsupported GGUF version %d" % version)
        n_tensors = read_u("Q")
        n_kv = read_u("Q")
        for _ in range(n_kv):
            read_string()
            skip_value(read_u("I"))
        names = []
        for _ in range(n_tensors):
            names.append(read_string())
            dims = read_u("I")
            take(8 * dims + 4 + 8)  # dims, ggml type, offset
    return names


def expected_inventory(tensor_names):
    """{layer: sorted expert kinds} from GGUF tensor names."""
    inventory = collections.defaultdict(set)
    for name in tensor_names:
        match = GGUF_EXPERT_RE.match(name)
        if match:
            inventory[int(match.group("layer"))].add(match.group("kind"))
    return {layer: sorted(kinds) for layer, kinds in sorted(inventory.items())}


def backend_matches(printed, expected):
    """ggml truncates backend names to 5 characters in the debug record."""
    return printed == expected[:5] or printed == expected


def collect(text, op):
    """Return {layer: {kind: [backend, ...]}} for MUL_MAT_ID expert nodes."""
    found = collections.defaultdict(lambda: collections.defaultdict(list))
    for match in NODE_RE.finditer(text):
        if match.group("op") != op:
            continue
        name = EXPERT_NAME_RE.match(match.group("name"))
        if not name:
            continue
        found[int(name.group("layer"))][name.group("kind")].append(match.group("backend"))
    return found


def completion_failures(text):
    """Fail partial logs: the harness completion marker must exist with rc=0."""
    matches = list(COMPLETE_RE.finditer(text))
    if not matches:
        if COMPLETE_MARKER in text:
            return ["malformed completion marker (expected 'HARNESS_RUN_COMPLETE rc=<n>' on its own line)"]
        return ["partial log: no %s marker (run did not finish)" % COMPLETE_MARKER]
    rc = int(matches[-1].group("rc"))
    if rc != 0:
        return ["run did not succeed: %s rc=%d" % (COMPLETE_MARKER, rc)]
    return []


def check(text, expect, inventory, op="MUL_MAT_ID", layers=None, require_complete=True):
    """Return (failures, report_lines).  Pure function for unit tests.

    inventory: {layer: [expert kinds]} expected from the model (see expected_inventory).
    layers:    optional subset of inventory layers to check (None = all).
    """
    failures = []
    lines = []
    if require_complete:
        failures.extend(completion_failures(text))
    if not inventory:
        failures.append("empty expected inventory: no expert tensors in the model")
        return failures, lines

    selected = sorted(inventory) if layers is None else sorted(set(layers))
    for layer in selected:
        if layer not in inventory:
            failures.append("layer %d requested but the model has no expert tensors for it" % layer)

    found = collect(text, op)
    if not found:
        failures.append("no %s expert node records found (was GGML_SCHED_DEBUG=2 set?)" % op)
        return failures, lines

    for layer in selected:
        if layer not in inventory:
            continue
        kinds_found = found.get(layer, {})
        missing = []
        off_backend = []
        seen = []
        for kind in inventory[layer]:
            backends = kinds_found.get(kind, [])
            if not backends:
                missing.append(kind)
                continue
            for backend in backends:
                seen.append(backend)
                if not backend_matches(backend, expect):
                    off_backend.append("%s=%s" % (kind, backend))
        for kind in missing:
            failures.append("layer %d: missing %s node for expert kind %s" % (layer, op, kind))
        if off_backend:
            failures.append("layer %d: expert nodes not on %s: %s" % (
                layer, expect, ", ".join(sorted(set(off_backend)))))
        status = "BAD" if (missing or off_backend) else "OK"
        lines.append("blk.%d: %-4s kinds=%s backends=%s" % (
            layer, status, ",".join(inventory[layer]), " ".join(sorted(set(seen)))))
    return failures, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", required=True, help="stderr of a GGML_SCHED_DEBUG=2 run")
    parser.add_argument("--expect", required=True, help="expected backend name, e.g. Vulkan0")
    parser.add_argument("--gguf", required=True, help="model GGUF; expert inventory is read from its tensor names")
    parser.add_argument("--layers", default=None, help="optional subset of layers, e.g. 0-19 (default: all)")
    parser.add_argument("--op", default="MUL_MAT_ID")
    args = parser.parse_args(argv)

    if not os.path.isfile(args.log):
        print("PLACEMENT: FAIL")
        print("  - log not found: %s" % args.log)
        return 1
    try:
        inventory = expected_inventory(read_gguf_tensor_names(args.gguf))
    except (OSError, ValueError) as exc:
        print("PLACEMENT: FAIL")
        print("  - cannot read expert inventory: %s" % exc)
        return 1
    with open(args.log, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    layers = parse_layers(args.layers) if args.layers else None
    failures, lines = check(text, args.expect, inventory, args.op, layers)
    print("expert inventory from %s: %d layer(s), %d (layer, kind) pair(s)" % (
        os.path.basename(args.gguf), len(inventory), sum(len(k) for k in inventory.values())))
    print("placement of %s expert nodes, expect %s:" % (args.op, args.expect))
    for line in lines:
        print("  " + line)
    if failures:
        print("PLACEMENT: FAIL")
        for item in failures:
            print("  - %s" % item)
        return 1
    print("PLACEMENT: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
