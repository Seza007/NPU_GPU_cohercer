# NPU_GPU_cohercer

Heterogeneous **NPU + iGPU** local LLM inference on **AMD Ryzen AI 300** ("Krackan 1" / Strix — XDNA 2 AIE2P NPU + RDNA 3.5 Vulkan iGPU) using an **unmodified `llama.cpp`** and the zero-fork ABI v2 dynamic backend [`libggml-xdna.so`](./ggml-xdna/).

On unified-memory APUs, offloading large models across Vulkan iGPU + CPU host buffers often hits the `amdgpu` GTT allocation ceiling (`radv/amdgpu` GTT OOM) during prompt prefill. `ggml-xdna` places overflow layers in `XDNA_Host` (`AMDXDNA_BO_SHARE`) with zero GTT overhead, routes prefill matrix multiplications (`M >= 32`) to the XDNA 2 NPU via precompiled MLIR-AIE/IRON T1 kernels, and keeps `M = 1` decode on Zen 5 CPU with automatic TDR CPU failover.

## Quickstart

```bash
# 1. Check kernel, /dev/accel/accel0, xrt-smi, GTT/UMA headroom, binaries, and profiles
./cohercer doctor

# 2. Build libggml-xdna.so, run CTest, and optionally install IRON + compile a model profile
./cohercer install
# Optional: ./cohercer install --setup-iron --build-profile qwen38-27b

# 3. Size your context window against GTT and UMA budgets from any GGUF header
./cohercer ctx-budget --model 27b
./cohercer ctx-budget --model /path/to/model.gguf --ngl 36

# 4. Serve OpenAI-compatible API + Web UI on http://127.0.0.1:8080
# Default (--preset auto): selects 27b @ 16K when >= 18 GiB RAM is free, else 9b @ 32K alongside desktop apps
./cohercer serve --daemon
# Or explicitly pick a preset (use 9b with browsers/IDEs open; 27b needs >= 18 GiB free RAM; --force overrides preflight)
./cohercer serve --preset 9b --daemon        # plain Vulkan fast path, -ngl 99
# ./cohercer serve --preset 9b-npu --daemon  # hybrid NPU demo (-ngl 16 + XDNA), slower prefill
# ./cohercer serve --preset 27b --daemon
./cohercer status

# 5. Chat via terminal REPL or single-shot prompt (or open http://127.0.0.1:8080 in a browser)
./cohercer chat
./cohercer chat --message "Summarize how hybrid NPU+iGPU execution avoids GTT OOM."

# 6. Stop cleanly and print flushed NPU telemetry (dispatches, TFLOPS, hw_faults)
./cohercer stop
```

### OpenAI-Compatible API Usage

When `./cohercer serve` is running, `llama-server` exposes:
- **Web UI**: `http://127.0.0.1:8080`
- **OpenAI API**: `http://127.0.0.1:8080/v1/chat/completions`

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello!"}]}'
```

### Open-Source Agent Harness (OpenCode)

Wire [OpenCode](https://opencode.ai/) directly to your local XDNA 2 NPU + Vulkan iGPU server (with `reasoning_content` extraction via `--reasoning-format deepseek`):

```bash
# Preview or merge provider config into ~/.config/opencode/opencode.jsonc
./cohercer harness opencode --ctx 32768 --write

# Launch OpenCode against Qwen 3.8 27B or Qwen 3.5 9B
opencode -m cohercer/qwen3.8-27b
```

## Verified Live Silicon Benchmarks

Measured on **AMD Ryzen AI 7 350** (8-core Zen 5, Radeon 860M RDNA 3.5, XDNA 2 Krackan 1 NPU, 24 GB UMA / `11.38 GiB` GTT, Linux `7.2.14`, XRT `2.21.75`, unmodified `llama.cpp b1-ece963f`):

| Model | File Size | `ngl` | Hybrid (`libggml-xdna.so` Mode 2a) | Stock Vulkan + CPU | NPU T1 Telemetry |
|---|---|---|---|---|---|
| **Qwen3.8-27B Q4_K** | `15.66 GiB` | `36` | **`42.18 t/s`** `pp512` / **`3.53 t/s`** `tg64` | Crashed (`radv/amdgpu` GTT OOM) | `471` dispatches (`2.37 TFLOPS` wall / `3.21 TFLOPS` kernel), `0` faults |
| **Qwen3.5-9B Q4_K_M** (`9b-npu`) | `5.24 GiB` | `16` | `88.56 t/s` `pp512` / `10.43 t/s` `tg64` | **`222.07 t/s`** `pp512` / `10.09` `tg64` (`ngl 99`, the `9b` preset) | T1 prefill verified, `0` faults |
| **Qwen2.5-1.5B Q4_K_M** | `~1.0 GiB` | `all` | T1 NPU prefill verified | Baseline OK | `0` faults |

> [!NOTE]
> Unmodified `llama-server` and `llama-cli` require `-dev Vulkan0` so `llama.cpp` invokes `ggml_backend_load_all()` and discovers `libggml-xdna.so` via `GGML_BACKEND_PATH`. `./cohercer serve` adds `-dev Vulkan0` and configures all `GGML_XDNA_*` environment variables automatically.

## Context Window Sizing (`ctx-budget`)

Modern **3:1 hybrid Gated-DeltaNet + GQA-4** models (such as Qwen 3.5 / Qwen 3.8) have a much smaller per-token KV cache than dense transformers: only 1 in 4 layers stores K/V history (`head_count_kv=4`), while the remaining 3 in 4 layers maintain a fixed-size recurrent SSM state independent of context length.

Use `./cohercer ctx-budget` to inspect exact GTT and UMA footprints from any GGUF header before launching:

```bash
./cohercer ctx-budget --model 27b
./cohercer ctx-budget --model 9b --kv-type q8_0
./cohercer ctx-budget --model /path/to/any-model.gguf --ngl 24 --kv-type all
```

It parses only the GGUF v2/v3 metadata header (never loading tensor weights), evaluates context tiers from `4K` to `256K` across `q8_0`, `f16`, and `q4_0` KV quantization, tags each tier `SAFE`, `TIGHT`, or `OOM`, and recommends maximum safe context windows.

## Repository Layout

| Path | Description |
|---|---|
| [`./cohercer`](./cohercer) | Portable CLI launcher (`doctor`, `install`, `ctx-budget`, `serve`, `status`, `stop`, `chat`) |
| [`ggml-xdna/`](./ggml-xdna/) | Zero-fork ABI v2 `llama.cpp` backend (`libggml-xdna.so`), IRON T1 kernels, profile compiler, and evaluation suite |
| [`plans/01_local_admin_agent/`](./plans/01_local_admin_agent/) | Plan 1: Local Admin Agent stack & test suite |
| [`plans/02_hybrid_gui_council/`](./plans/02_hybrid_gui_council/) | Plan 2: Hybrid GUI & dual-accelerator runtime experiments |
| [`run_tests.sh`](./run_tests.sh) | Top-level test runner across all workspace suites |
| [`CHANGELOG.md`](./CHANGELOG.md) | Release history (`v1.0.3`) |
| [`LICENSE`](./LICENSE) | MIT License |

## Running Tests

```bash
bash run_tests.sh
```

## License

Licensed under the [MIT License](./LICENSE).
