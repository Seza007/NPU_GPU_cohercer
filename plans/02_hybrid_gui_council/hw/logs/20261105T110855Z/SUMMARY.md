# Hardware exit run — 20261105T110855Z

Device: Ryzen AI 7 350 laptop (per task brief). All commands were local. No sudo, setup apply, power-cap changes, real user data, real denylist, or cloud requests were used.

Thermal sampling used hwmon at 2 second intervals. CPU/GPU warning threshold: 88°C. Abort thresholds: any reading ≥95°C, sensor crit reached, or 3 consecutive readings ≥92°C. **Thermal abort occurred: NO.** The fake-hot unit test separately exercised an abort and killed only its child process group.

| Phase | Result | Duration | Peak CPU | Peak GPU | Peak NVMe | Reason |
|---:|---|---:|---:|---:|---:|---|
| 0 | **FAIL** | 2.6s | 79.9°C | 53.0°C | 42.9°C | Read-only setup verification failed: disk swap priority 10 absent; `systemctl show user-1000.slice` failed; `flm validate` reported no NPU device. Vulkan heap parser reported 22.76 GiB, but `vulkaninfo` segfaulted after producing output. |
| 1 | **SKIPPED** | — | — | — | — | Phase 0 did not pass, so the plan's phase-order gate prevented benchmark runs. `llama-bench` and GGUF files are missing; only FLM qwen3.5:4b and qwen3.5:9b appear installed. |
| 2 | **SKIPPED** | — | — | — | — | Phase 0 did not pass; no local brain server/model harness was started. |
| 3 | **SKIPPED** | — | — | — | — | Phase 0 did not pass; no memory test/index workload was started. |
| 4 | **SKIPPED** | — | — | — | — | Phase 0 did not pass; mock evaluation was not started. |
| 5 | **SKIPPED** | — | — | — | — | Phase 0 did not pass; no cvector workload was started. |
| 6 | **SKIPPED** | — | — | — | — | Phase 0 did not pass; no hands test or real-use audit inspection was started. |

## Phase 0 findings

- `vulkaninfo` terminated with a segmentation fault; its partial output still reported one 22.76 GiB heap, meeting the 19 GiB parser threshold.
- The kernel command line lacks the optional TTM parameters, but the verifier warned only because the detected Vulkan heap already meets its threshold.
- `/dev/zram0` priority 100 passed; no disk swap at priority 10 was found.
- `systemctl show user-1000.slice -p MemoryMax -p MemoryHigh` failed in this environment.
- `flm validate` reported `No NPU device found` (the tool identified platform `aie2p`). No NPU benchmark was attempted.

## Commands to run after Phase 0 is corrected

These steps were skipped because the build plan requires the preceding phase to pass. The runner did not execute any of them.

- Phase 0: review `bash setup/install.sh --dry-run`, then apply the approved setup yourself with `bash setup/install.sh --apply`; complete the BIOS/kernel items in `setup/BIOS.md` and `setup/kernel-cmdline.md`, reboot if required, and rerun `bash setup/verify.sh`. This run did not apply any changes.
- Phase 1: Phase 0 blocked execution. Read-only inventory found FLM `qwen3.5:4b` and `qwen3.5:9b` installed, but not `lfm2.5:1.2b`; `llama-bench`, `llama-server`, both cvector generator names, and `models/` GGUFs are missing. No model was pulled. After Phase 0 passes and missing local prerequisites are supplied, run the documented rows with an 8K synthetic prompt:

  ```bash
  python3 -m bench.make_long_prompt --tokens 8192 -o /tmp/bench-long-prompt.txt
  bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped
  bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt --test prefill-8k-npu --row prefill-npu --model-name Qwen3.5-4B --power-cap uncapped -- --verbose
  bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 0 -n 128 --test baseline-vulkan --row baseline-vulkan --model-name Qwen3.5-4B --power-cap uncapped
  bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B --power-cap uncapped
  bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 --test capped-vulkan --row capped-vulkan --model-name Qwen3.5-4B --power-cap 25
  bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25
  bash bench/run_flm.sh --model lfm2.5:1.2b --prompt-file /tmp/bench-long-prompt.txt --test mod --row mod --model-name LFM2.5-1.2B
  python3 -m bench.report
  ```

  The mod row additionally requires `flm pull lfm2.5:1.2b` if the user chooses to fetch it; Vulkan and brain rows require a local `llama-bench` build and the named GGUFs. The capped rows require the user to verify/apply the documented 25 W cap themselves; this run never invokes `ryzenadj`.
- Phase 2 live exit: start the configured local brain server/model, then run `python3 -m brain.toolcall_harness` (60 attempts; target 60/60).
- Phase 3 live exit: configure the local NPU embedder and run `python3 -m memory.cli index --dir /path/to/project --dir /path/to/notes`, then validate 10 project questions locally.
- Phase 4 synthetic regression: `python3 -m eval.run_eval --mode mock --denylist eval/data/denylist.synthetic.txt --out eval/results/phase4-mock.json`. The 50-query live exit requires local endpoints and user-maintained data, which this run did not access.
- Phase 5 model-backed exit: generate synthetic pairs with `python3 -m cvector.pairs --output-dir cvector/data --count 120 --seed 0`; after installing the local model and generator, run the `cvector/make_cvector.sh` and `cvector/scale_sweep.sh --execute` commands in [`cvector/README.md`](../../../cvector/README.md).
- Phase 6: run `python3 -m unittest discover -s hands/tests -t .`, then complete the documented one-week daily-use exit and review local audit records yourself.

Detailed sensor and command logs are in this directory. `phase-0/setup-verify/temps.csv` records the guarded Phase 0 readings; `preflight/temps.csv` records starting temperatures. `thermal-guard-unit.log` records the simulated abort test.

An earlier runner version began an idle cooldown after Phase 0. Once Phase 0 was confirmed failed, that wait was interrupted before any next-phase command started; the sampled temperatures are in `cooldown-before-phase-1/temps.csv` (CPU stayed near 79°C). The corrected runner now stops at a failed Phase 0 gate and writes all later phases as skipped.
