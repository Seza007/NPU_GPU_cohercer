# Plan checkbox coverage

Generated from `Local Admin Agent — Build Plan.md` by `test_plan_conformance.py`.

| Phase | Plan checkbox | Status | Evidence |
| ---: | --- | --- | --- |
| 0 | BIOS: UMA frame buffer to minimum (512 MB or auto) | hardware-only | `setup/BIOS.md` |
| 0 | Kernel cmdline: `ttm.pages_limit=5242880 ttm.page_pool_size=5242880` (\~20 GB GTT); confirm with `vulkaninfo` | hardware-only | `setup/kernel-cmdline.md; setup/verify.sh` |
| 0 | zram (zstd, ram/4, priority 100) plus an 8 GB disk swapfile at priority 10; `vm.swappiness=180` | code-implemented | `setup/zram-generator.conf; setup/make-swapfile.sh; setup/99-admin-agent.conf` |
| 0 | Cap the desktop: `systemctl set-property user-1000.slice MemoryHigh=4.5G MemoryMax=5G` | code-implemented | `setup/slice-cap.sh` |
| 0 | NPU stack: kernel 7.0+ or `amdxdna-dkms`, memlock unlimited, IOMMU on; `flm validate` passes | hardware-only | `setup/limits.d/99-admin-agent.conf; setup/npu-check.sh` |
| 0 | Power cap with `ryzenadj` around 25 W | code-implemented | `setup/ryzenadj-cap.service` |
| 1 | Fill every row of the benchmark log | hardware-only | `bench/run_flm.sh; bench/run_llama_bench.sh` |
| 1 | Apply decision gates 1–4 | code-implemented | `bench/report.py` |
| 2 | Brain as a systemd service: `llama-server --jinja -ngl 99 -fa on -ctk q8_0 -ctv q4_0 --mlock --slot-save-path`; `MemorySwapMax=0`, `OOMScoreAdjust=-900` | code-implemented | `brain/llama-server.service; brain/render_unit.py` |
| 2 | Pass tools through the OpenAI `tools` field; thinking off for execution steps | code-implemented | `brain/client.py` |
| 2 | Try Qwen Code or opencode as the harness before writing a custom loop | code-implemented | `brain/opencode.json; brain/qwen-code-settings.json` |
| 3 | RAG index over repos and notes, embeddings on the NPU (Embedding-Gemma-300M) | code-implemented | `memory/index.py; memory/embed.py` |
| 3 | `project_state.md` as long-term memory; the brain appends durable decisions | code-implemented | `memory/state.py` |
| 3 | Stable prompt prefix first (system prompt + state summary) for prompt caching | code-implemented | `memory/prompt.py` |
| 3 | Compaction at \~70% context: summarize, write facts to the state file, reset | code-implemented | `memory/compaction.py` |
| 3 | Truncate or grep build logs and tool output before they enter context | code-implemented | `memory/truncate.py` |
| 3 | Optional: load the project as a \~100K prefix once and save the slot to disk | code-implemented | `memory/slots.py` |
| 4 | Brain writes outbound requests through a JSON schema or GBNF grammar: problem class, abstract setup, question, constraints; no free-text field | code-implemented | `common/schemas.py; gate/grammar.gbnf; gate/brain_request.py` |
| 4 | Deterministic scrub: regex for IPs, paths, emails, hostnames, part numbers; a denylist of project, IP-core, client and repo names | code-implemented | `gate/scrub.py` |
| 4 | Mod (LFM2.5-1.2B on NPU) returns constrained JSON: leaky flag, suspect spans, rewrite | code-implemented | `gate/mod.py; common/schemas.py` |
| 4 | Leaky → bounce back to the brain; clean → scrub again → manual approval → cloud | code-implemented | `gate/pipeline.py` |
| 4 | Cloud advisor receives only the sanitized question, no project context | code-implemented | `gate/cloud.py` |
| 5 | Write 50–100 contrastive pairs (leaky vs generic) using invented projects, never real data | code-implemented | `cvector/pairs.py` |
| 5 | `llama-cvector-generator` on the brain; apply with `--control-vector-scaled`, tune the scale | code-implemented | `cvector/make_cvector.sh; cvector/scale_sweep.sh` |
| 5 | Optional: bake the direction into the GGUF weights | hardware-only | `cvector/BAKE_IN.md` |
| 5 | Re-run the 50-query eval and compare with Phase 4 | hardware-only | `eval/run_eval.py` |
| 6 | Tool allowlist; destructive commands need my approval | code-implemented | `hands/allowlist.toml; hands/policy.py` |
| 6 | Log every outbound request locally for audit | code-implemented | `hands/audit.py; gate/pipeline.py` |
| 6 | One week of daily use; note failures in `project_state.md` | hardware-only | `hands/failures.py; memory/state.py` |

Summary: 22 code-implemented; 7 hardware-only; 0 missing.
