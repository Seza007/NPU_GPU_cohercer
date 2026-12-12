#!/usr/bin/env python3
"""Op histogram for mlir-aie 1.4.5 txn (v0.1) .insts.bin streams.

Walks the stream (4-word header; WRITE 6 words, BLOCKWRITE size bytes at word 3,
MASKWRITE/MASKPOLL 7 words, NOOP 1 word, custom ops >= 128 size bytes at word 1)
and prints per-opcode counts. Exit status 1 if any file contains MASKPOLL (opcode 4)
or fails to walk cleanly, so it can gate bundle installs.
"""
import struct
import sys
from collections import Counter

NAMES = {0: "WRITE", 1: "BLOCKWRITE", 3: "MASKWRITE", 4: "MASKPOLL", 5: "NOOP",
         128: "TCT", 129: "DDR_PATCH", 130: "READ_REGS", 131: "RECORD_TIMER", 132: "MERGE_SYNC"}


def histogram(path):
    raw = open(path, "rb").read()
    if len(raw) % 4:
        raise ValueError("size not a multiple of 4")
    w = struct.unpack("<%dI" % (len(raw) // 4), raw)
    n_ops, txn_size = w[2], w[3]
    if txn_size != len(raw):
        raise ValueError(f"TxnSize {txn_size} != file size {len(raw)}")
    h, i = Counter(), 4
    while i < len(w):
        op = w[i] & 0xFF
        if op == 0:
            step = 6
        elif op == 1:
            step = w[i + 3] // 4
        elif op in (3, 4):
            step = 7
        elif op == 5:
            step = 1
        elif op >= 128:
            step = w[i + 1] // 4
        else:
            raise ValueError(f"unknown opcode {op} at word {i}")
        if step <= 0:
            raise ValueError(f"zero-size op at word {i}")
        h[NAMES.get(op, str(op))] += 1
        i += step
    if i != len(w):
        raise ValueError("stream overruns")
    if sum(h.values()) != n_ops:
        raise ValueError(f"NumOps {n_ops} != walked {sum(h.values())}")
    return h


def main(argv):
    bad = 0
    for p in argv:
        try:
            h = histogram(p)
        except Exception as e:  # noqa: BLE001
            print(f"{p}: ERROR {e}")
            bad += 1
            continue
        print(f"{p}: " + ", ".join(f"{k} {v}" for k, v in sorted(h.items())))
        if h.get("MASKPOLL"):
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
