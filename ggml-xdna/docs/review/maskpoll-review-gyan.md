# Review: v0.1 MASKPOLL validation

**Commit:** `f5ee5e2` (`xdna-seq: accept MASKPOLL and NOOP in the mlir-aie v0.1 validator`)

**Verdict: fix first.** The encoding additions are correct, but MASKPOLL currently passes validation for arbitrary addresses and match conditions. Since accepted streams reach hardware, the validator should reject known write-only ShimDMA targets (at minimum BD configuration and task-queue registers), or apply an explicit allow-list of readable status registers. Keep the valid device-status polls used by generated streams.

## Findings

### [P2] Restrict MASKPOLL to readable, supported registers

`ValidatorV01::parse_op` verifies the 28-byte size and that the encoded column is in range, then accepts every register address, row, value, and mask. In particular, it does not reject polls of ShimDMA BD configuration words or task-queue push registers, which are write targets rather than status registers. Such a poll can never satisfy its condition and can stall the transaction. An impossible condition (`Value & ~Mask != 0`) is also accepted.

The new synthetic “good” fixture compounds this gap: `test_v01_maskpoll` polls `BD_BASE` with value/mask `1/1`, a configuration word, and expects validation to succeed. Use a real readable status target for the positive fixture, and add negative cases for BD and task-queue targets and impossible conditions. Avoid blanket rejection of polls on registers not previously written: valid status registers are updated by hardware. The real q6k stream's poll at word 2129 reads column 3, row 0, offset `0x1d228`, mask `0x00400000`, value `0`; local `xaiemlgbl_params.h` identifies `0x1d228` as `NOC_MODULE_DMA_MM2S_STATUS_0`.

A stuck poll is bounded by the host's XRT `wait2` timeout in the T1 path (`compute_dispatch_timeout_ms`, with a 500 ms minimum in the cited path); timeout invokes `handle_fault_recovery`, which aborts the run and recreates the hardware context before CPU fallback. This prevents an unbounded host wait, but a bad accepted poll still forces a hardware fault/recovery path and may spend the dispatch timeout there.

### [P3] Add a positive NOOP regression case

Opcode 5 is correctly defined as `XAIE_IO_NOOP` in the local aie-rt enum, and the one-word parser case is consistent with `XAie_NoOpHdr`. However, the new test only changes an opcode to unsupported opcode 2; it never verifies that a v0.1 stream containing NOOP validates. Add a positive NOOP fixture so future changes do not accidentally remove this newly accepted operation.

## Encoding and test review

- `TxnEncoding.h` in the installed mlir-aie 1.4.5 environment declares MASKPOLL as opcode 4 and emits seven words: opcode, reserved word, 64-bit register offset, value, mask, and size 28. Its comment says the MASKPOLL and MASKWRITE headers agree field-for-field. The local aie-rt `XAie_MaskPoll32Hdr` has the same field sequence and size as `XAie_MaskWrite32Hdr`.
- The v1.0 parser in `xdna-seq.cpp` uses the same seven-word framing and size check, and checks the column for MASKPOLL without recording it as a write. The new v0.1 behavior matches that policy.
- The test covers acceptance, malformed size, and out-of-range column. It does not positively test NOOP, and its accepted BD-address poll is not a sound hardware-valid positive example.
- Per the supplied run report, `test_seq_validator` passed 34,749 checks and all 11 qwen38-27b bundles validated. This review did not rerun tests.
