# Inkling 2 Mini: fitting load and G-K3 (2026-11-29)

Source logs: `bench/inkling/logs/gk3/` (gitignored). The agent running this was
ended by the kernel OOM killer; this summary was written from its logs.
Build: `~/llama.cpp-vkscale/build-v1c`. Model: Inkling-2-Mini-UD-Q4_K_M.

## Load attempts (`-ngl 99`)

| `--n-cpu-moe` | `--no-host` | Vulkan0 model MiB | CPU/host model MiB | Result |
|---|---|---|---|---|
| 14 | no | 7706 | 8124 (Vulkan_Host) | `ErrorDeviceLost` during load |
| 14 | yes | 7706 | 8124 | `ErrorDeviceLost` after load |
| 18 | yes | 5519 | 10311 | `ErrorDeviceLost` after load |
| 20 | yes | 4425 | 11404 | **generated text** |

`--n-cpu-moe 19` was not tried, so 20 is not proven to be the minimum.

## `--n-cpu-moe 20 --no-host` (single run)

- Prompt: 0.33 tokens/s (20 tokens). Generation: 0.83 tokens/s (32 tokens).
- Vulkan0 use: 11585 MiB of 12163 (model 4425, context 371, compute 6788).
- Output was on-topic for "The capital of France is" (reasoning text pointing to
  Paris). Quality beyond this is unverified.
- The telemetry CSV has many `mem_avail_kb = 0` rows; they are not explained, so
  minimum MemAvailable is unverified. Lowest non-zero samples were about 1.2 GiB.
- `MUL_MAT_ID` placement for this run: not analysed.

## G-K3 perplexity: UNVERIFIED

Gate: mean KLD <= 0.003, |dPPL| <= 0.3 %, top-1 >= 98.5 %.
The CPU-only reference (`llama-perplexity -ngl 0 -c 2048 --save-all-logits`)
was killed by the kernel OOM killer at 22:23:17. No logits, no comparison.
