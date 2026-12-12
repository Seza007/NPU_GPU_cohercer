# Review: q6k MASKPOLL regeneration

**Commit:** `7f10007` (`q6k IRON sequence: await last A/B fill per step so no MASKPOLL is emitted`)

**Verdict: merge.** The sequence change is consistent with the installed IRON 1.4.5 TaskGroup semantics and the per-channel shim DMA queue depth. The checked-in histogram tool decodes the listed v0.1 operation layouts correctly. I found no merge-blocking issue.

## Findings

### [P3] Tighten malformed-size checks in `txn_op_histogram.py`

The walker derives BLOCKWRITE and custom-op word counts by integer-dividing their byte `Size` fields by four, but does not reject a non-word-aligned size (or a size smaller than the relevant header). A malformed stream can therefore be walked at a truncated boundary and could be counted as clean if the remaining words happen to parse and `NumOps` matches. The current cached streams all have correct framing, and this does not affect the independent zero-MASKPOLL result below. Consider validating minimum sizes and `Size % 4 == 0` before advancing.

## Review details

- Installed `TaskGroup.pipelined` explicitly keeps `depth` groups in flight and finishes the oldest when a new group is added. With depth 2, the prior step is finished after the next step's body has issued its work.
- For each A or B shim channel and step, there are at most two taps (`pairs[0]` and `pairs[1]`). Waiting on the last tap emits its await after earlier same-channel tap tasks. A/B use distinct shim allocations/channels (MM2S_0 and MM2S_1); each has task-queue depth 4. Two steps times two taps reaches, but does not exceed, four outstanding tasks per channel. The A fill is omitted for columns without an A shim channel.
- A and B fills do not deadlock behind the awaited C drain: IRON records a `wait=True` operation as an action in the group; it emits the group's awaits when `finish()` runs, after the Python loop body has issued the A/B fills. Thus the C drain task and inputs are enqueued before the wait is emitted. Worker order consumes A/B before producing C.
- Independently ran the committed histogram walker over every cached `*.insts.bin` (31 files, excluding backups): exit 0 and zero opcode-4 MASKPOLL entries in every file. The q6k `n1024/k5120` stream reports BLOCKWRITE 512, DDR_PATCH 512, WRITE 512, MASKWRITE 320, TCT 320, MASKPOLL 0.
- Checked both `insts` and `xclbin` SHA-256 entries for all present manifest bundles: 62 files hashed, zero mismatches, zero missing files.
- The added TCT count for the representative stream is 192 (128 to 320), but 336 MASKPOLL ops disappear. TCT is 16 bytes and MASKPOLL is 28 bytes in the v0.1 format: total instruction-op count moves from 2,128 to 2,176 (+48, about 2.3%), while encoded operation bytes decrease by 6,336 bytes. The extra waits may have runtime cost, but these counts do not suggest a material transaction-size regression; estimating execution-time impact requires timing data.
- Compared `txn_op_histogram.py` against `xdna-seq.cpp`: WRITE is 6 words, v0.1 BLOCKWRITE size is at word 3, MASKWRITE/MASKPOLL are 7 words, NOOP is one word, and custom operations use the size at word 1. These offsets match the v0.1 layouts documented in `xdna-seq.cpp`.

No NPU or model was run as part of this review.
