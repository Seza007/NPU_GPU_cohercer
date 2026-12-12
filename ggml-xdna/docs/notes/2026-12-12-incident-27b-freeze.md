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

## Follow-up investigation (2026-12-13)

Read-only follow-up using the retained journals, current sysfs/configuration, and the 2026-12-12 result artifacts. Current sysfs and configuration values are post-reboot observations; they do not reconstruct the freeze-time device state.

### Journal and suspend evidence

- `journalctl --list-boots` identifies the affected boot as `-1` (`facab6f9…`), from 07:00:44 to its last entry at 11:58:29. Boot `0` starts at 13:05:44. `last -x` marks the 07:01 login as `crash` and shows the subsequent 13:05 boot, consistent with an unclean end but not diagnostic of its cause.
- At 11:24:37, systemd-logind says `suspend-then-hibernate` was requested by client PID 1731 (`upowerd`). The kernel entered `s2idle` at 11:24:38 and resumed at 11:56:44, about 32 minutes later. The run began at 11:57:22, about 38 seconds after resume. The journal identifies the requesting service but not what caused it to request sleep. The inspected systemd sleep/logind configuration contains only packaged commented defaults; the current Hypridle config has lock and DPMS listeners, no suspend command. These current settings do not establish the exact incident-time trigger.
- Resume messages show amdgpu SMU resume success and GPU ring initialization, NVMe queue initialization, and a reset of USB device `3-5`. The ADATA drive was enumerated earlier as a UAS device on `usb 4-2`; at suspend the kernel only logs `[sda] Synchronizing SCSI cache`. There are no logged `[sda]` disconnect/reset, I/O error, or re-enumeration messages through the journal cutoff. The `3-5` reset is a different USB address; `lsusb` was unavailable to identify that device. ACPI BIOS method errors appear during resume, but no associated failure is recorded.
- In the 11:50–11:59 kernel/full journal window, there is no recorded OOM kill, MCE, thermal event, IOMMU fault, hung-task report, watchdog, panic/oops, or NVMe/ADATA reset. The only amdxdna messages in the run window are the two `Failed to mmap dma buf -22` / `Failed insert pages, ret -22` pairs at 11:57:23. The journal then stops abruptly. `/sys/fs/pstore` exists, but is root-owned mode 0750 and could not be listed by this unprivileged inspection, so its contents remain unknown. The journal grep found no panic/oops/BUG/RCU-stall evidence beyond normal RCU startup lines.

### Device limits, storage, and later reproductions

- Current `/sys/module/ttm/parameters/pages_limit` is 2,982,804 pages, or 12,217,565,184 bytes (11.38 GiB). This exactly matches current `mem_info_gtt_total`; `dma32_pages_limit` is 524,288 pages and `page_pool_size` is 0. The 10,879,999,999-byte (10.88 GiB) memguard ceiling is about 0.50 GiB below that TTM limit. Freeze-time sysfs values were not captured, so the current limit is a comparison point rather than a direct measurement of the incident state.
- The GGUF path resolves to `/run/media/eternal_whisker/ADATA SC610/models/...gguf`, on `/dev/sda2`, `ntfs3`, mounted read-only. Its size is 16,810,714,400 bytes (15.65 GiB). The root filesystem currently has 15 GiB free, so the model does not fit there as-is; copying internally would first require freeing additional space, with margin for normal filesystem overhead.
- The same mmap error pair recurs at model load in the later `15-27b-npu` probe and `17-27b-npu-retry` artifacts. The 15 probe also logged `Unsupported op 4` and R-9 CPU recovery, then memguard killed it at the `MemAvailable` guard; it did not freeze. The 17 retry completed its probe and three measured reps with zero guard breaches and zero hardware faults despite the same mmap pair on load. The 14-smoke D/D2 artifacts show memguard stopping runs without a machine freeze at 11.378 GiB and 10.916 GiB GTT (about 12.2 GB and 11.7 GB). These values put D at the current reported TTM limit and D2 near it; the guard termination shows that high GTT is guardable, although it cannot rule out an interaction unique to the post-resume run.

### Ranked hypotheses

1. **Post-suspend/resume device or driver-state interaction — strongest lead, still unproven.** The run started only 38 seconds after an `s2idle` resume, and resume reinitialized amdgpu before the run. This close timing is more distinctive than the recurring mmap pair. Against: there is no explicit amdgpu fault in the journal, and later loads with the same mmap errors completed without a freeze.
2. **Combined GTT/system-memory pressure — plausible contributor.** The incident's last memguard sample was around 10.14 GiB GTT and 3.1 GiB `MemAvailable`; the stop ceiling was 10.88 GiB, below the current 11.38 GiB TTM limit. Later D/D2 runs reached higher GTT and were stopped by memguard without a host freeze, and the incident has no recorded OOM or strong PSI signal. Pressure alone is therefore not demonstrated as the cause.
3. **USB/NTFS3-backed mmap page-fault stall — plausible but weakly evidenced.** The 15.65 GiB mapped model resides on the read-only NTFS3 USB SSD, so a blocked device/filesystem read could stall threads faulting model pages. Against: no disconnect, reset, or I/O error for `sda` is logged at resume or before the journal cutoff; the observed USB reset is on another address. A silent controller/device stall remains possible because the journal ends abruptly.
4. **The amdxdna `mmap -22` errors as a direct cause — weak.** The pair is repeatable on non-freezing loads, including the clean 17 retry. The 15 probe had a separate unsupported-op/R-9 issue and was terminated by a memory guard, with no freeze. The error may mark an NPU/driver condition or contribute in combination, but is not sufficient on its own in these observations.
5. **OOM, thermal/MCE, watchdog, or logged kernel panic — little supporting evidence.** No such event appears before the journal cutoff; pstore could not be inspected. Abrupt journal cessation still leaves an unlogged hang, hard reset, or power event possible.

### Mitigations to consider (not applied)

- Prevent suspend during every long model run with `systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block --why=model-run ...`; the logged sleep was requested before this run, so inhibition should cover the full workload lifecycle and any preparatory work that must not be interrupted.
- Prefer running from an internal SSD or other reliable local filesystem. The current root has 15 GiB free versus a 15.65 GiB model, so free additional space first or use another volume with adequate capacity; do not attempt an in-place copy onto `/` at its current free-space level.
- If the selected llama.cpp build/backend supports it, evaluate a non-mmap load mode (for example the proposed `--load-mode none`/anonymous mode) to reduce reliance on page faults against the external NTFS3 SSD. Confirm the exact supported option and its memory cost before use.
- As a controlled follow-up, compare a guarded run from local storage with suspend inhibited, logging amdgpu/amdxdna, USB/SCSI, GTT, `MemAvailable`, and PSI continuously. If testing from USB, identify the SSD's USB device path and consider disabling autosuspend for that device only. The incident journal does not show the drive disconnecting, so avoid a global autosuspend change as an untested workaround.
