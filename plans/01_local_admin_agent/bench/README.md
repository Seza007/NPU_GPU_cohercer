# bench/

Phase 1 benchmarks for the local admin agent. Two thin wrappers record llama-bench
(Vulkan) and FLM (NPU) runs as JSON, `parse.py` normalizes every format they read,
and `report.py` prints the plan's benchmark-log table and applies decision gates 1–4.

Covers these plan checkboxes:

- Phase 1 — *Fill every row of the benchmark log*
- Phase 1 — *Apply decision gates 1–4*
- Research track — *Gate 1 result recorded in the benchmark log* (the gate 1 line in the report)

Python stdlib only. The scripts never change system state: they read `sensors -j`,
run the benchmark, and write `bench/results/<test>-<timestamp>.json` by default. Applying a power cap
is your job (the 25 W unit lives in `setup/`).

## What a result file holds

```json
{
  "kind": "llama-bench" | "flm",
  "test": "prefill-8k-vulkan",
  "row": "prefill-vulkan",
  "model": "Qwen3.5-4B",
  "engine": "vulkan",
  "power_cap": 25 | "uncapped" | null,
  "created_at": "2026-11-04T09:00:00+00:00",
  "command": "llama-bench -m model.gguf -p 8192 -n 128 -o json",
  "prefill_tok_s": 610.4,
  "decode_tok_s": 18.6,
  "peak_temp_c": 82.1,
  "temp_source": "gpu_edge",
  "temps": {"cpu_tctl": 78.0, "gpu_edge": 82.1},
  "bench": [ ... raw llama-bench rows ... ]
}
```

Temperatures are sampled with `sensors -j` (synchronously before and after the
benchmark run, plus once per second in a background loop); `peak_temp_c` is the
hottest reading across all sensors, `temp_source` names it.

## Run on the laptop

Everything runs from the project root. Each command writes one result file, so the
same command can be re-run; when two files map to the same row, `report.py` uses the
newest.

```bash
cd ~/development/NPU_GPU_cohercer

# 1. One synthetic ~8192-token prompt, reused by every FLM run.
python3 -m bench.make_long_prompt --tokens 8192 -o /tmp/bench-long-prompt.txt

# 2. Baseline decode, NPU (FLM) -> plan row "Baseline decode / NPU (FLM)"
bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt \
  --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped

# 3. Prefill, 8K prompt, NPU (FLM) -> "Prefill, 8K prompt / NPU (FLM)"
#    FLM must print prefill and decode tok/s: enable verbose (append -- --verbose,
#    or whatever flag your FLM build uses for it).
bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt \
  --test prefill-8k-npu --row prefill-npu --model-name Qwen3.5-4B --power-cap uncapped \
  -- --verbose

# 4. Baseline decode, Vulkan -> "Baseline decode / Vulkan + CPU"
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 0 -n 128 \
  --test baseline-vulkan --row baseline-vulkan --model-name Qwen3.5-4B --power-cap uncapped

# 5. Prefill, 8K prompt, Vulkan -> "Prefill, 8K prompt / Vulkan, -ngl 99"
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 \
  --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B --power-cap uncapped

# 6. Capped run -> "Capped run / Vulkan, -ngl 99", power cap 25 W
#    Apply the cap with the documented setup/ryzenadj-cap.service before this run.
#    Do not run ryzenadj from the benchmark wrapper; see setup/README.md for the
#    unit installation/activation procedure and restoring normal limits.
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 \
  --test capped-vulkan --row capped-vulkan --model-name Qwen3.5-4B --power-cap 25

# 7. Brain -> "Brain / Qwen3.6-35B-A3B IQ3 / Vulkan", 25 W cap
bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 \
  --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25

# 8. Mod -> "Mod / LFM2.5-1.2B / NPU (FLM)"
bash bench/run_flm.sh --model lfm2.5:1.2b --prompt-file /tmp/bench-long-prompt.txt \
  --test mod --row mod --model-name LFM2.5-1.2B

# 9. Table + gates (and the same markdown saved to a file)
python3 -m bench.report
python3 -m bench.report --markdown-out bench/results/benchmark-log.md
```

`-p 0` asks llama-bench for decode only. If your build rejects `0`, use `-p 512`
instead; the tg row is what gets recorded.

The capped 4B row above is the Gate 3 measurement and needs the 25 W cap active;
the `setup/ryzenadj-cap.service` unit is the supplied mechanism. The Brain row is
also labelled 25 W and should be measured with the cap active. `--dry-run` on
either wrapper prints its proposed benchmark and sensor commands without executing
them or creating result files.

Run rows 4–7 with `--no-sensors` only on a machine without lm_sensors; peak
temperature is then absent from that result file.

## Row ids

| `--row` | Plan row |
| --- | --- |
| `baseline-npu` | Baseline decode / Qwen3.5-4B / NPU (FLM) |
| `baseline-vulkan` | Baseline decode / Qwen3.5-4B / Vulkan + CPU |
| `prefill-npu` | Prefill, 8K prompt / Qwen3.5-4B / NPU (FLM) |
| `prefill-vulkan` | Prefill, 8K prompt / Qwen3.5-4B / Vulkan, -ngl 99 |
| `capped-vulkan` | Capped run / Qwen3.5-4B / Vulkan, -ngl 99 / 25 W |
| `brain` | Brain / Qwen3.6-35B-A3B IQ3 / Vulkan / 25 W |
| `mod` | Mod / LFM2.5-1.2B / NPU (FLM) |

If you run a script without `--row`, `report.py` guesses from model and engine; pass
`--row` when it matters.

The two 4B baseline rows are pre-seeded in the report with the plan's measured
~19 / ~18–19 tok/s and ~80 °C. A result file for those rows replaces the seed.

## Reading the report

The table keeps the plan's exact columns. `~` marks a value pasted from the plan;
an empty cell has not been measured yet.

Gate semantics: **PASS** means the gate's condition holds and its stated decision
applies; **FAIL** means the numbers do not satisfy it; **PENDING** means the data is
missing. The decisions section then states hybrid track go/drop, whether to keep the
25 W cap, and whether the brain quant is ok or should drop. Thresholds used:

| Gate | Rule used here |
| --- | --- |
| 1 | NPU prefill ≥ 2× Vulkan prefill, or roughly equal (within ±10%) and ≥5 °C cooler |
| 2 | NPU prefill within ±10% of Vulkan |
| 3 | Capped decode ≥ 90% of uncapped Vulkan decode |
| 4 | Brain decode < 10 tok/s |

Gate 3 compares capped decode with uncapped Vulkan decode from `baseline-vulkan`
(not the NPU baseline). With only the plan's ~18–19 tok/s seed present it uses the
18.5 tok/s midpoint and marks that baseline as preseeded in the gate line. A measured
baseline replaces the seed.

## Parsers

`python3 -m bench.parse ...` is the shared normalizer used by both scripts:

```bash
python3 -m bench.parse llama-bench bench/results/raw.json # pp/tg rows -> prefill/decode
python3 -m bench.parse flm flm.log                      # FLM verbose -> rates
python3 -m bench.parse sensors snapshot.json            # k10temp Tctl / amdgpu edge
python3 -m bench.parse sensors-peaks samples.jsonl      # peak temps over a run
python3 -m bench.parse estimate-tokens prompt.txt       # ~tokens (4 chars/token)
python3 -m bench.parse sample-sensors --interval 1      # JSONL, one line per second
```

FLM output shapes understood: labelled `prefill`/`decode` tok/s lines, llama.cpp-style
`prompt eval time = ... tokens per second` lines, `TTFT` plus a token count (prefill is
derived), combined one-line summaries, `TPS:`, ANSI escapes and `\r` progress output.
A single unlabelled `N tokens/s` is treated as decode, never as prefill.

## Notes

- `bench/results/` holds measurements from your machine; keep real run files local.
- The scripts need `llama-bench` / `flm` and `sensors` on `PATH`; no downloads.
- `make_long_prompt.py` output is invented prose — no names, paths or project data.

## Tests

```bash
python3 -m unittest discover -s bench/tests -t .
```

Fixtures under `bench/tests/fixtures/` are synthetic samples of each format; one gate
test covers every PASS / FAIL / PENDING branch.
