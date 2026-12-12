# Row 15: 27b NPU probe failure and q6k bundle repair

## Verdict: **Probe failed; repaired bundles passed the next probe gate**

After validator changes `f5ee5e2` and `c7fe8df` accepted `MASKPOLL`, validation let the q6k T1 bundles through, but the kernel driver rejected the operation with **`Unsupported op 4`**. Server stderr then recorded **R-9 NPU fault recovery** and CPU failover. During the ensuing run, `MemAvailable` fell below the 2.50 GiB memguard floor: the raw trigger was 2.483 GiB, with exit 137. The artifacts establish the sequence but do not isolate the memory drop's cause. They show no completed measured NPU reps; this was a failed probe gate, not a performance result. The cause of the earlier morning freeze also remains undetermined by these artifacts.

The `q6k` IRON sequence emitted queue-space `MASKPOLL` waits because A/B shim fills were left unawaited. Commit `2fc0475` restored validator rejection of `MASKPOLL`, preventing another unsupported transaction from reaching the driver. The sequence was then fixed in `7f10007`: await the last A/B fill per channel and step so the queue has room without emitting `MASKPOLL`. Merge `5139ac0` includes the repair and validator tooling. The regeneration report was reported as covering eight bundles with NPU NMSE ≤ `2.9e-12`; that report is not present in the saved row 15/17 result directories, so the count and NMSE cannot be independently checked here.

The probe also exposed a stale toolchain pairing: the default plan selected the API v2 plugin from `ggml-xdna/build` alongside `~/llama.cpp`, while the tested v3 plugin needed the Inkling llama.cpp tree. Commit `1ba02ec`, merged in `8527443`, pairs dense XDNA presets with `llama.cpp-inkling` and `build-v3`.

The follow-up retry (row 17) passed its probe with 187 T1 dispatches. It completed 561 NPU T1 dispatches across three measured reps, with no inference fault or guard trigger. That established functionality, while the separate comparison still favored Vulkan+CPU overall.

Raw artifacts: ignored files in `docs/results/2026-12-12/15-27b-npu/` and `17-27b-npu-retry/`, including kernel logs, server stderr, memguard, census, and XDNA stats.

Cross-check (notesiitm, 2026-12-12): confirmed the opcode-4/R-9/guard sequence and retry facts against saved logs and JSON; regeneration count/NMSE and the morning freeze cause remain unverified by retained artifacts.
