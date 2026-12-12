# 2026-12-12 incident: 27b run freeze / unexpected reboot

## Scope and evidence

Read-only review of `journalctl -b -1` and the 27b artifacts. This note records the journaled sequence and hypotheses; the journal does not establish a machine restart or its cause. Times are local +05:30. The model result artifacts are under `ggml-xdna/docs/results/2026-12-12/13-27b-AB/` and the raw journal is the previous boot.

## Timeline

| Time | Observation |
|---|---|
| 11:56:44 | `systemd-sleep` reports return from `suspend-then-hibernate`; kernel logs `PM: suspend exit`, and systemd logs user-slice thawing. The journal does not specifically log this run scope thawing. |
| 11:57:22 | Guarded 27b `llama-server` scope starts for NPU-labelled rep 1 (`-ngl 36`, ctx 4096). |
| 11:57:23 | Kernel amdxdna reports `amdxdna_insert_pages: Failed to mmap dma buf -22` and `amdxdna_gem_obj_mmap: Failed insert pages, ret -22` twice. |
| 11:57–11:58 | Run artifacts show T1 bundles ignored (`unknown transaction opcode 4`), `npu_t1_dispatches=0`. Memguard samples continue during second request prefill; near end GTT is about 10.14 GiB, `MemAvailable` about 3.1 GiB, PSI low (roughly 0–8% in recorded samples), no OOM event. |
| 11:58:29 | Last journal entry in previous boot. There is no orderly shutdown sequence after this point in the journal. |
| 11:58:58 | Last memguard sample, during second request prefill. Sampling stops without a guard trigger recorded. |

## What is known

Only NPU-labelled rep 1 completed; it produced pp 28.57 t/s and tg 2.83 t/s. The T1 path did no NPU dispatch, so this is not NPU performance data. GTT and available-memory samples were high-pressure signals but below configured stop criteria at the last sample; the recorded PSI was modest and `oom_kill` remained zero.

## Hypotheses to investigate

- Suspend/resume may have disrupted device or driver state; it preceded the run by about 38 seconds.
- The amdxdna DMA buffer mmap errors indicate a device/driver problem during the run, but logs do not establish that they caused the freeze.
- The journal ends at 11:58:29 without a recorded shutdown sequence. This is consistent with an unclean or incomplete journal, but does not establish a reboot, power loss, kernel hang, or reset.
- Memory/GTT pressure could have contributed, but the final samples show no OOM and low PSI; current evidence does not establish it as the cause.

## Follow-up

Preserve kernel/firmware logs from the next boot and correlate hardware event records, power source, suspend policy, and amdxdna state. Disable automatic suspend during guarded long model runs; do not treat this incident as a model OOM or as evidence of an NPU hardware fault without further evidence.

Cross-check (notesiitm, 2026-12-12): Corrected claims about a run-scope thaw and restart cause; the journal supports suspend/resume, run activity, DMA mmap errors, and its final recorded entry only.
