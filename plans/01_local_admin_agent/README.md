# Local Admin Agent

This repository contains the software and runbooks for the local admin agent
described in [Local Admin Agent — Build Plan.md](Local%20Admin%20Agent%20%E2%80%94%20Build%20Plan.md).
All checked-in evaluation names, paths, identifiers, and query content are
synthetic. Keep any real denylist, real query file, result, and index local.

## Package map and plan coverage

| Package | Plan phase | Plan checklist coverage |
|---|---:|---|
| `setup/` | 0 | BIOS and kernel notes; zram, swap, sysctl and slice-cap artifacts; NPU checks; power-cap unit; read-only exit verification. User applies system changes on the laptop. |
| `bench/` | 1 | Benchmark log rows and decision gates 1–4 from local benchmark result files. |
| `brain/` | 2 | llama-server unit template; tool definitions and thinking-off request; OpenCode/Qwen Code config examples; 20-attempt-per-task tool harness. |
| `memory/` | 3 | RAG index and NPU embedding client; project state; stable prompt prefix; compaction; output truncation; optional slot helpers. |
| `gate/` | 4 | Constrained outbound schema; deterministic scrub and denylist; mod verdict; bounce/rebrief; second scrub; approval; sanitized cloud boundary; local audit default. |
| `eval/` | 4–5 | Synthetic gate evaluation and leak/over-clean metrics; local real mode uses only configured/overridden brain and mod endpoints, with captured cloud and injected approval. |
| `cvector/` | 5 | Synthetic contrastive pairs; generator and scale-sweep scripts; optional bake-in notes. |
| `hands/` | 6 | Tool allowlist and approval rules; append-only audit; failure notes consumed by memory state. |
| `common/` | Shared | Canonical TOML endpoints and paths, configuration loader, and wire schemas. |

## Laptop runbook

Run phases in order. Do not proceed until the preceding phase exit test passes.
Commands below are intended for the target laptop. The setup apply command makes
system changes; the scripts and tests in this repository do not apply them.

### Phase 0 — Setup

```bash
bash setup/install.sh --dry-run       # inspect the dry-run
bash setup/install.sh --apply         # apply and confirm the listed setup steps
bash setup/verify.sh                  # read-only Phase 0 exit check
```

Complete the manual BIOS/kernel items in `setup/README.md`, reboot when needed,
and confirm the verifier reports `PHASE 0: PASS`.

### Phase 1 — Benchmarks

Run the synthetic 8K prompt and all seven benchmark rows in order:

```bash
python3 -m bench.make_long_prompt --tokens 8192 -o /tmp/bench-long-prompt.txt
bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt \
  --test baseline-npu --row baseline-npu --model-name Qwen3.5-4B --power-cap uncapped
bash bench/run_flm.sh --model qwen3.5:4b --prompt-file /tmp/bench-long-prompt.txt \
  --test prefill-8k-npu --row prefill-npu --model-name Qwen3.5-4B --power-cap uncapped -- --verbose
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 0 -n 128 \
  --test baseline-vulkan --row baseline-vulkan --model-name Qwen3.5-4B --power-cap uncapped
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 \
  --test prefill-8k-vulkan --row prefill-vulkan --model-name Qwen3.5-4B --power-cap uncapped
bash bench/run_llama_bench.sh -m models/qwen3.5-4b-q4_k_m.gguf --ngl 99 -p 8192 -n 128 \
  --test capped-vulkan --row capped-vulkan --model-name Qwen3.5-4B --power-cap 25
bash bench/run_llama_bench.sh -m models/Qwen3.6-35B-A3B-IQ3_XXS.gguf --ngl 99 -p 8192 -n 128 \
  --test brain --row brain --model-name Qwen3.6-35B-A3B-IQ3 --power-cap 25
bash bench/run_flm.sh --model lfm2.5:1.2b --prompt-file /tmp/bench-long-prompt.txt \
  --test mod --row mod --model-name LFM2.5-1.2B
python3 -m bench.report
python3 -m bench.report --markdown-out bench/results/benchmark-log.md
```

The capped and brain rows require the 25 W cap active. `-p 0` requests
decode-only; if the installed llama-bench rejects it, use `-p 512`. Apply
decision gates 1–4 before choosing the brain model/quant. Full options and
measurement notes are in `bench/README.md`.

### Phase 2 — Brain and tool calling

```bash
python3 -m unittest discover -s brain/tests -t .
bash brain/install-unit.sh --dry-run
```

After installing and starting the configured local llama-server and checking
its flags, run the live laptop harness:

```bash
python3 -m brain.toolcall_harness
```

It must pass `ls`, `read`, and `edit` across 20 attempts each (60/60 total).

### Phase 3 — Memory and context

Configure the local NPU embedding endpoint in `common/config.toml`, then index
the intended project and notes:

```bash
python3 -m memory.cli index --dir /path/to/project --dir /path/to/notes
python3 -m memory.cli search 'a question about the indexed project'
python3 -m memory.cli state show
```

Keep the index path in the configured local path. Validate 10 project questions
in a fresh session with the local embedder and state summary.

### Phase 4 — Privacy gate and evaluation

Create local-only files such as `eval/data/denylist.local.txt` and
`eval/data/queries.local.jsonl`. Do not commit them. The query file is JSONL with
the same record shape as the synthetic `eval/data/queries.jsonl`, including an
`id`, `raw` constrained request, `label`, `secret_spans`, and
`essential_terms`. Use 50 real queries kept on the laptop, and use your own
denylist:

```bash
python3 -m unittest discover -s gate/tests -t .
python3 -m unittest discover -s eval/tests -t .
python3 -m eval.run_eval --mode real \
  --denylist eval/data/denylist.local.txt \
  --queries eval/data/queries.local.jsonl \
  --out eval/results/phase4-local.json
```

`real` contacts only the configured local brain and mod endpoints. It keeps
approval injected as yes and captures the cloud payload without a cloud request.
Review leak and over-clean rates locally. The checked-in synthetic corpus is a
regression fixture, not a substitute for the laptop's 50 queries.

### Phase 5 — Control vector

Generate synthetic pairs and inspect the dry-run. Check the installed
`llama-server --help` syntax; the sweep detects the `FILE SCALE` and
`FILE:SCALE` forms. Use `--control-vector-format` if automatic detection cannot
read the local build's help text.

```bash
python3 -m cvector.pairs --output-dir cvector/data --count 120 --seed 0
bash cvector/make_cvector.sh
bash cvector/scale_sweep.sh --denylist eval/data/denylist.local.txt \
  --queries eval/data/queries.local.jsonl
bash cvector/make_cvector.sh --model models/Qwen3.6-35B-A3B-IQ3_XXS.gguf \
  --output cvector/data/direction.gguf --execute
bash cvector/scale_sweep.sh --execute \
  --model models/Qwen3.6-35B-A3B-IQ3_XXS.gguf \
  --vector cvector/data/direction.gguf \
  --denylist eval/data/denylist.local.txt \
  --queries eval/data/queries.local.jsonl
```

Replace the sample model path with the chosen local brain GGUF. Inspect dry-run
commands and the server help before using `--execute`. Each executed sweep writes
`eval/results/cvector-scale-<scale>.json` under the repository root (pass
`--out-dir` to override) and refuses to start if its port is already in use, so
stop the Phase 2 brain service or choose another `--port` first. Compare each
report with the Phase 4 report; leak rate should fall without over-clean rate
rising.

### Phase 6 — Execution and hardening

```bash
python3 -m unittest discover -s hands/tests -t .
python3 -m hands.audit_tail
```

Review the local outbound audit, use only allowlisted tools, and approve
destructive commands deliberately. Complete the plan's one-week daily-use
exit test and append any failures to local project state.

## Local software checks

Run the synthetic package and integration suite from the repository root:

```bash
bash run_tests.sh
```

This does not run models, hardware benchmarks, system changes, or cloud calls.
