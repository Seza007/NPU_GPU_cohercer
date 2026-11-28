# Implementation Plan: NPU–GPU Hybrid Computer-Use & Privacy-Gated Local Agent on 24 GB Ryzen AI 7 350

**Status:** Council-ratified engineering plan (ready for Phase 0 execution; no system changes applied yet).  
**Target hardware:** Lenovo IdeaPad Slim 5 14AKP10 (`83HX`), AMD Ryzen AI 7 350 (`Krackan Point`), 22.76 GiB usable DDR5 unified RAM, Radeon 860M (`gfx1152`, 8 CU RDNA 3.5), XDNA2 NPU (`aie2p`, 8 columns / 32 compute tiles), Arch Linux (`7.2.14-arch1-1`).  
**Council record:** [`council/RECOMMENDATION.md`](council/RECOMMENDATION.md) (Option B: 5 of 6 seats, 6 of 7 weighted; Option C dissent from `pragmatist-critic`: 1 of 6 seats, 1 of 7 weighted; 6 of 6 unanimous formal closure of bespoke Option 3), backed by 81/81 verified claims in [`council/VERIFICATION.md`](council/VERIFICATION.md), [`council/ADDENDUM-01A.md`](council/ADDENDUM-01A.md), and [`council/ADDENDUM-01B.md`](council/ADDENDUM-01B.md).  
**Repo guardrails:** Do **not** edit [`Local Admin Agent — Build Plan.md`](Local%20Admin%20Agent%20%E2%80%94%20Build%20Plan.md) or [`CONTRACTS.md`](CONTRACTS.md). All Python code remains Python 3.14 stdlib-only (`unittest`), shell scripts use `set -euo pipefail` (`bash -n`), and all system/sudo/model-download actions are documented and executed explicitly by the user.

---

## 1. Executive Summary & Architectural Decision

### 1.1 The Decision (Council Option B)
Build a **two-lane, mutually exclusive, runtime-agnostic** inference stack behind the repository's existing OpenAI-compatible HTTP contract (`common/config.toml`), paired with an external privacy gate (`gate/`), a new GUI capture/action-safety layer (`gui/`), and an offline numerical parity harness (`parity/`):

1. **Formally close bespoke Option 3** (custom zero-copy `amdxdna` DMA-BUF + MLIR-AIE/IRON NPU LLM prefill sharing GPU weights) and spend **0 spike days** on it. All 6 council seats converged on closing it on verified physics, layout, and kernel grounds (§1.2, §7.1).
2. **Fix Phase 0 physical, kernel, cgroup, and harness blockers first** (free ≥ 45 GiB disk for sequential workflow or ≥ 75 GiB concurrent; raise GPU0 GTT above 11.38 GiB; fix `setup/verify.sh` `llvmpipe` false positive; move inference daemons out of the 5 GiB `user-1000.slice` cap into `agent-inference.slice` with positive `OOMScoreAdjust`; remove `--mlock` conflicts; enforce observed zero-egress sandboxing on all FLM units including existing `embed-gemma`).
3. **Run a strictly sequential Phase 1 head-to-head benchmark (2–3 days, synthetic data only):**
   - **Lane 1 (Portable Anchor — `llama.cpp`):** Mainline `llama.cpp` pinned at `≥ b12611` + PR `#32735` (+ `#32740` when present), running `unsloth/Inkling-2-Mini-GGUF/Mainline_Support/` (`UD-Q3_K_XL` → `UD-IQ4_XS` control) with `-c 16384 -ub 256` vs `-c 32768 -ub 128` (0.75 GiB bias buffer, avoiding the 3.00 GiB `-ub 512` blowup), comparing **Vulkan RADV** against a native **ROCm 10.x `gfx1152`** bundle (`lemonade-sdk/llamacpp-rocm`).
   - **Lane 2 (Off-the-Shelf NPU Challenger — `FLM >= v1.0.14`):** `FastFlowLM/Inkling-2-Mini-NPU2` (16.09 GiB, `xgrammar` JSON schema + OpenAI tools, running BF16 ViT on XDNA2 via reused Qwen3-VL-4B vision xclbins) inside a verified zero-egress `agent-inference.slice` (`IPAddressDeny=any`, `IPAddressAllow=localhost`, observed `IPAccounting=yes` egress = 0). Permanent production adoption past Phase 3 additionally requires one demonstrated local rebuild from pinned MIT `ROCm/FastFlowLM/flm-dev-kit/` sources passing parity.
4. **Build the missing agent safety and GUI layers before autonomous clicks (Phases 2–3):**
   - Minimal GUI screenshot capture + input automation + strict **per-step action-token cap (`≤ 45–60` tokens/step)** so `≥ 10 tok/s` decode meets interactive wall-clock latency.
   - **GUI Action-Safety Policy** (allowlist, mandatory human confirmation on destructive UI actions, screen text treated strictly as untrusted data, ≥ 20-screen prompt-injection red-team).
   - **Task-Level Numerical Parity Harness** against offline CPU-`mmap` `UD-Q8_K_XL` (`≥ 98%` identical UI click-element selection across 50 synthetic screenshots + `0` regressions across 60 runs of `brain/toolcall_harness.py`; embedding deviation tracked as a regression canary).
   - **On-Demand, Context-Isolated Privacy Reviewer** (`gate/pipeline.py` fail-closed preserved at **0 GiB resident RAM** during GUI steps; separate short-lived process loaded only during outbound escalation, evaluated against a ≥ 100-case `--mode real` privacy suite).
   - **`daily-operator` 5-Task Desktop Acceptance Pilot** (`5/5` real 10–20-step tasks, 0 rescues, 0 destructive surprises, `p50 ≤ 8.0 s/step`, `p95 ≤ 12.0 s/step`, `decode ≥ 10 tok/s`, 0 browser OOMs, `< 1` major fault/s post-warmup, `≤ 88 °C` at 25 W).
5. **Keep Option 2 (Reuse-Only ViT-Only NPU Offload) strictly gated and unbuilt (Phase 4, 0 days upfront):** Only open if FLM fails adoption, best stock GPU fails the 5-task latency/thermal gate, GPU ViT is proven dominant (`≥ 45%` TTFT & `≥ 3.0 s`, or `≥ 40%` & `≥ 1.5 s` with `≥ 40%` per-encode energy win), and reusing MIT `flm-dev-kit` vision xclbins behind `llama.cpp`'s verified `mtmd_helper_decode_image_chunk` API predicts `≥ 1.5–2.0 s` p50 step savings.

### 1.2 Why Full Zero-Copy NPU Prefill Sharing GPU Weights (Option 3) Was Closed
The user's initial hypothesis—running the LLM inferencer/prefill on the XDNA2 NPU while holding main model weights on GPU/unified RAM—was evaluated rigorously across all 6 seats and refuted on six verified technical barriers (`ADDENDUM-01A` items 2, 7, 8; `VERIFICATION.md` V8, V19, V34, V36, V73, V77):

| Barrier | Verified Evidence | Impact on Option 3 |
|---|---|---|
| **MoE expert roofline** | Inkling 2 Mini's 128 routed experts hold **92.7% of parameters** (24.46B/26.4B) and **77.1% of active per-layer FLOPs** (`V73`). A 1,296–1,500 token screenshot sends only **M ≈ 81–94 tokens/expert** (~333 FLOP/B at Q4_K) across **6,144 ragged expert GEMMs/screenshot**. | Bandwidth- and dispatch-bound on XDNA2's ~53–60 GB/s fabric, not compute-bound; cannot exploit the 50 TFLOPS BFP16 peak. |
| **Dispatch & context-reload overhead** | `atassis/xdna-engine` (`docs/data-movement-thesis.md`, `V77`) reports roughly 100% data-movement-bound execution without deep fusion: **91% on-chip dispatch**, **~80% context reload**, **97.6–99.2% idle compute**. | Per-op `ggml` offload over 6,144 expert GEMMs stalls on dispatch/reload; only whole-model fused runtimes (like FLM) amortize it. |
| **GGUF block-size & repack mismatch** | `ggml-common.h` block sizes for `Q8_0` (34 B), `Q4_0`/`IQ4_NL` (18 B), `Q6_K` (210 B), `Q3_K` (110 B), `IQ3_XXS` (98 B) are **not 4-byte multiples** (`V34`), and `ggml-cpu/repack.cpp` repacks CPU tensors (`V36`). | XDNA2 lacks hardware GGUF dequant; repacking duplicates weights (violating 22.76 GiB RAM), and parsing internal `repack.cpp` layouts creates a brittle weekly fork. |
| **Kernel coherency (`SYNC_BO`)** | On Linux `7.2.14-arch1-1`, `DRM_IOCTL_AMDXDNA_SYNC_BO` returns **`-EOPNOTSUPP`** on imported DMA-BUF BOs (`V8`, `V38`); cache sync is forced onto exporter-side `DMA_BUF_IOCTL_SYNC` across two drivers (`amdgpu` ↔ `amdxdna`). | Removes the in-kernel NPU flush path on shared buffers and adds compositor-reset risk on the display iGPU. |
| **True iGPU vs NPU compute ratio** | Radeon 860M (8 CU @ 3.0 GHz RDNA 3.5) WMMA is **12.29 TFLOPS FP16/BF16** and **12.29 TOPS INT8** (`V19`). XDNA2 native BF16 is ¼-rate (**~12.5 TFLOPS**); only `bfp16ebs8` / INT8 hits ~50 TFLOPS peak (~3–5 TFLOPS estimated sustained on FLM's own dense ViT, `ROUND2-npu-architect` §1 G2). | The real dense speedup margin over the 860M is narrow and must be measured rather than assumed. |
| **Dominance by FLM test** | `FastFlowLM/Inkling-2-Mini-NPU2` (16.09 GiB, `FLM >= v1.0.14`) already runs whole-model Inkling NPU prefill using team-maintained fused AIE2P kernels (`V60`, `V61`). | Testing Lane 2 measures whole-model NPU prefill in 2–3 days with zero bespoke kernels; if FLM cannot beat GPU by ≥ 2×, bespoke Option 3 cannot either. |

### 1.3 System Architecture Overview

```mermaid
flowchart TD
    subgraph Desktop["user-1000.slice (Protected Desktop — Measured p95 Cap, Never OOM-Sacrificed)"]
        Browser["Firefox + Editor + Compositor"]
        Agent["GUI Agent Loop (gui/)\nCapture -> Action-Token Cap <=60 tok\nGUI Action-Safety Policy + Kill Switch"]
        Gate["External Privacy Gate (gate/)\nScrub#1 -> Isolated Mod -> Scrub#2\nDefault-Deny TTY Approval -> AuditLog"]
        RAG["Local Memory / RAG (memory/)\nSQLite + project_state.md"]
    end

    subgraph Inference["agent-inference.slice (MemoryHigh=16.5G, MemoryMax=17.5G, OOMScoreAdjust=+300)"]
        direction TB
        HTTP["Shared OpenAI HTTP Boundary (127.0.0.1)\nconfig-selected via common/config.toml"]
        Lane1["Lane 1: llama-server (b12611+ & #32735)\nVulkan RADV or Native ROCm 10.x gfx1152\nMainline_Support/ UD-Q3_K_XL or UD-IQ4_XS\n-c 16384 -ub 256 or -c 32768 -ub 128"]
        Lane2["Lane 2: flm serve (>= v1.0.14)\nFastFlowLM/Inkling-2-Mini-NPU2 (16.09 GiB)\nIPAddressDeny=any + IPAddressAllow=localhost\nObserved Egress=0 + MIT Rebuild Gate"]
        Opt2["Phase 4 Conditional Only (Unbuilt):\nOption 2 ViT-Only NPU Offload\nMIT flm-dev-kit Qwen3-VL-4B xclbins\n-> mtmd_helper_decode_image_chunk()"]
        Lane1 -. "systemd Conflicts=\n(NEVER co-resident)" .- Lane2
        Opt2 -. "Plain-copy 9-18 MB\nHash+StepID guard" .-> Lane1
    end

    subgraph OnDemand["On-Demand Isolated Aux Services (Zero Resident RAM During GUI Loops)"]
        Mod["Short-Lived Leak Reviewer\nlfm2.5-it:1.2b (0.94 GiB, IPAddressDeny=any)\nOR CPU llama-server if FLM is Brain"]
        Embed["FLM embed-gemma:300m (0.61 GiB)\nIPAddressDeny=any (Zero-Egress Sandbox)"]
    end

    Cloud["Frontier Cloud Advisor API\n(Sanitized OutboundRequest Only)"]

    Agent --> HTTP
    HTTP --> Lane1
    HTTP --> Lane2
    Agent --> Gate
    Gate --> Mod
    Gate -->|"Manual TTY 'yes' + Audit fsync"| Cloud
    RAG --> Embed
```

---

## 2. Verified Hardware, OS & Repository Reality Sheet

### 2.1 Ground-Truth Hardware & Software Spec (81/81 Claims Verified)

| Subsystem | Verified Reality on This Laptop | Verification Ref |
|---|---|---|
| **Chassis & RAM Bus** | Lenovo IdeaPad Slim 5 14AKP10 (`83HX`), **DDR5 SO-DIMMs only** (NO 128 GB/s LPDDR5X-8000). `pp_dpm_mclk` peaks at `2,400 MHz` (consistent with 2×12 GB DDR5-4800, 76.8 GB/s peak; root `dmidecode` not yet run). Prior `Qwen3.5-4B` ~19 tok/s on 2.75 GB implies **~52 GB/s sustained bandwidth** (dual-channel confirmed). | `V1`, `V6`, `V20`, `V25`, `V30` |
| **Usable RAM & Swap** | `MemTotal = 23,862,436 kB` (**22.76 GiB**). Swap: `/dev/zram0` 4.0 GiB (prio 100); **no** priority-10 disk swapfile. | `V2` |
| **Disk Capacity (BLOCKER)** | Sole root/home partition `/dev/nvme0n1p7` (195 GiB) is **92% full** with **16.28 GiB** (`17,479,929,856 B`) free. | `V26`, `V27` |
| **iGPU (`Radeon 860M`)** | `gfx1152`, 8 CUs @ 3.0 GHz RDNA 3.5; WMMA **12.29 TFLOPS FP16/BF16**, **12.29 TOPS INT8**, 24.58 TOPS INT4. Mesa `26.2.6-arch1.1`, Vulkan `1.4.354` (`RADV KRACKAN1`). VRAM carve-out `512 MiB`. **Current GTT cap is 11.38 GiB** (`ttm.pages_limit` unset; `SUMMARY.md`'s 22.76 GiB was GPU1 `llvmpipe` CPU!). | `V2`, `V4`, `V7`, `V18`, `V19` |
| **XDNA2 NPU (`aie2p`)** | 8 columns, 32 compute tiles, 4 MiB L2, 8 shim DMA tiles; FW `1.1.2.64`, `amdxdna` `0.10`, XRT `2.21.75`, `/dev/accel/accel0`, `flm validate` PASS. Peak **~50 TFLOPS `bfp16ebs8` / 50 INT8 TOPS**; pure native BF16 is ¼-rate (**~12.5 TFLOPS**); measured fabric ~53–60 GB/s (of 62.7 GB/s ceiling). | `V1`, `V3`, `V9`, `V19`, `V77` |
| **Kernel & `amdxdna`** | Arch Linux `7.2.14-arch1-1`. PRIME DMA-BUF import/export (`e486147c912f`, Linux 6.16) exists, **but** `DRM_IOCTL_AMDXDNA_SYNC_BO` returns **`-EOPNOTSUPP`** on imported DMA-BUFs (valid only on NPU-owned BOs). | `V3`, `V8`, `V37`, `V38`, `V43` |
| **ROCm Status** | Installed `/opt/rocm` is legacy **7.2.4** (`rocm-core`, `hip-runtime-amd`) with **no `rocblas`/`hipblas`**. Official `gfx1152` support starts in ROCm 7.13/10.0–10.2 (`llama.cpp#24129`, `lemonade-sdk/llamacpp-rocm`, AUR `rocm-gfx1152-bin`). | `V4`, `V40`, `V44`, `V46` |
| **Local `llama.cpp`** | Existing Vulkan build at `~/llama.cpp/build/bin/` (`ece963f`, 2026-08-15, `GGML_VULKAN=ON`, `GGML_HIP=OFF`, off PATH, pre-Inkling). Already exports `mtmd_helper_decode_image_chunk` (`tools/mtmd/mtmd-helper.h:99`). `clip.cpp` reads `mmproj` via `fin.read` (not `mmap`). | `V31`, `V32`, `V33`, `V79` |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` (Apache 2.0 + Model AUP, 2026-11-20): 26.4B MoE, 24 physical layers (6–17 looped 3× = 48 eff. layers), 128 experts (top-8), 3.4B unique / 5.4B eff. active, `sconv_kernel_size: 4`, `gate_rank: 64`, 8 eff. global streams (32 KiB/tok F16 KV, ~17 KiB/tok Q8_0 KV), 23-layer ViT (`hidden_size: 1024`, 20×20 patch, 2×2 merge → **1,296 tokens @ 1080p**). ScreenSpot Pro **76.5%** (vs Qwen3.8-27B 57.6%), but **+38% verbosity** and 63.4% non-hallucination rate. | `V11`, `V12`, `V15`, `V22`, `V72`, `V74` |
| **Mainline `llama.cpp` Inkling Requirements** | Minimum build **`b12611+`** (PR `#32704`; `b12600` gives perplexity ~130 gibberish) + **PR `#32735`** (AMD/Vulkan fix) + **PR `#32740`** (fused indexed-bias FA). Requires **`unsloth/Inkling-2-Mini-GGUF/Mainline_Support/`** (root GGUFs fail on mainline). `Mainline_Support/` has **no `mmproj`**; root `mmproj-F16.gguf` (639 MB / 0.60 GiB) mainline compatibility must be checked Day 1. Unfused bias buffer = `192 × ctx × -ub` (**3.00 GiB** @ 32K `-ub 512`; **0.75 GiB** @ `32K -ub 128` or `16K -ub 256`). | `V13`, `V14`, `V15`, `V69`, `V70`, `V78` |
| **FastFlowLM (FLM)** | Local installed: `flm v1.0.12` (binary-licensed `.xclbin`s). Upstream `ROCm/FastFlowLM` `main` open-sourced **`flm-dev-kit/`** under **MIT**. **`FastFlowLM/Inkling-2-Mini-NPU2`** (**16.09 GiB**: 15.47 GiB `model.q4nx` + 609.7 MiB BF16 ViT reusing Qwen3-VL-4B xclbins; publisher ViT 0.3 s @ 192 / 0.6 s @ 525 / 7.6 s @ 4,096 tok; rel-L2 0.11–0.15 vs BF16) merged `2026-11-25` (PR `#1131`), needs `FLM >= v1.0.14` (bundled in `ROCm/FastFlow-SDK` `fastflow-sdk-v0.1.0`, dated `2026-11-23` — 2-day gap must be verified Day 1). `ROCm/FastFlowLM#709` warns of `MAP_LOCKED` `err=-12` >~18 GB on 22.6 GB RAM. `lfm2.5-it:1.2b` = **0.94 GiB**; `embed-gemma:300m` = **0.61 GiB**. | `V16`, `V24`, `V59`–`V64`, `V80` |

### 2.2 Seven Existing Repository Blockers That Must Be Fixed First
1. **16.28 GiB free disk** on `/dev/nvme0n1p7` (`V26`) — blocks swapfile + every model download.
2. **`setup/checks.py` (`parse_vulkaninfo`) `llvmpipe` false positive** (`V7`) — parses all `memoryHeaps[N]` across all devices, accepting GPU1 `llvmpipe` (22.76 GiB) as a pass while GPU0 `RADV KRACKAN1` is stuck at 11.38 GiB GTT.
3. **`user-1000.slice` cgroup trap** (`V29`) — `brain/install-unit.sh` installs `llama-server.service` into `~/.config/systemd/user/` (inside `user-1000.slice`), which `setup/slice-cap.sh` caps at `MemoryMax=5G`.
4. **Browser-hostile service flags** (`V47`) — `brain/llama-server.service` hardcodes `/usr/bin/llama-server`, `-ctk q8_0 -ctv q4_0`, `--mlock`, `MemorySwapMax=0`, and `OOMScoreAdjust=-900` (causing OOM killer to sacrifice Firefox/compositor first and breaking evictable CPU-mmap experts).
5. **Stale model tags in `common/config.toml`** (`V49`) — specifies `qwen3.6-35b-a3b-iq3`, `lfm2.5:1.2b`, and `embedding-gemma:300m` (actual local FLM tags are `lfm2.5-it:1.2b` and `embed-gemma:300m`).
6. **Incomplete benchmark harness** (`V48`) — `bench/run_llama_bench.sh` runs text-only `llama-bench` and treats `--engine` strictly as a JSON label (never switching backends, measuring screenshots, logging offloaded layers, PSS, major faults, or package energy).
7. **Missing GUI, safety, parity, and real-mode eval layers** (`V51`–`V56`) — zero screenshot capture/click automation, zero GUI action-safety policy, zero `UD-Q8_K_XL` parity harness, mock-only privacy evals (`eval/results/`), and un-sandboxed FLM `embed-gemma` (`V56`).

---

## 3. Memory, Disk, Cgroup & OOM Architecture

### 3.1 Unified RAM Budget Tables (22.76 GiB Total Physical RAM)

All sizes below are in **binary GiB** (`1024³ B`) to eliminate the GB/GiB confusion found in `DOSSIER-01`. Before finalizing slice limits, measure clean desktop RSS (Firefox with normal tab count + editor + compositor, **with no council agent processes running**, `V28`). Target desktop reservation: **4.5–5.5 GiB** (`MemAvailable` floor during active inference: **≥ 2.0 GiB**).

| Mode / Configuration | Weights (GiB) | ViT `mmproj` (GiB) | KV Cache (GiB) | Unfused Bias (`192×ctx×ub`) | Runtime / Scratch Est. | Total Est. Brain RSS (GiB) | Fits w/ 5 GiB Desktop? |
|---|---:|---:|---:|---:|---:|---:|---|
| **Lane 1A (Primary Fit Test):** `UD-Q3_K_XL`, `16K / -ub 256`, Q8_0 KV | 12.69 | 0.60 | 0.35 | **0.75** | ~0.50 | **~14.89 GiB** | **YES** (~2.9 GiB headroom) |
| **Lane 1B (32K Context):** `UD-Q3_K_XL`, `32K / -ub 128`, Q8_0 KV | 12.69 | 0.60 | 0.65 | **0.75** | ~0.50 | **~15.19 GiB** | **YES** (~2.6 GiB headroom) |
| **Lane 1C (Accuracy Control):** `UD-IQ4_XS`, `16K / -ub 256`, Q8_0 KV | 14.65 | 0.60 | 0.35 | **0.75** | ~0.50 | **~16.85 GiB** | **TIGHT** (~0.9 GiB headroom; test full offload vs `-ot "exps=CPU"`) |
| **Lane 1D (Q4 Control):** `UD-Q4_K_XL`, `16K / -ub 256`, Q8_0 KV | 16.42 | 0.60 | 0.35 | **0.75** | ~0.50 | **~18.62 GiB** | **NO resident** (requires `-ot "exps=CPU"` mmap; reject if ≥ 1 maj fault/s) |
| **FORBIDDEN (`-ub 512` bug):** `UD-Q3_K_XL`, `32K / -ub 512`, F16 KV | 12.69 | 0.60 | 1.20 | **3.00** | ~0.50 | **~17.99 GiB** | **FORBIDDEN** (wastes 2.25 GiB on unfused bias) |
| **Lane 2A (FLM 16K):** `FLM v1.0.14` `Inkling-2-Mini-NPU2`, `-c 16384` | 15.47 | 0.60 (NPU) | ~0.60 | N/A | ~0.60 | **~17.27 GiB** (`MAP_LOCKED`) | **TEST FIRST** (near `#709` cliff; must prove zero `err=-12` & `MemAvailable ≥ 2 GiB`) |
| **Lane 2B (FLM 32K):** `FLM v1.0.14` `Inkling-2-Mini-NPU2`, `-c 32768` | 15.47 | 0.60 (NPU) | ~1.20 | N/A | ~0.60 | **~17.87 GiB** (`MAP_LOCKED`) | **HIGH `#709` RISK** (test after 16K passes) |
| **Offline Reference (Browser Closed):** `UD-Q8_K_XL` CPU-`mmap` | 21.30 (mmap) | 0.60 | 0.35 | 0.75 | ~0.50 | Evictable mmap | **OFFLINE ONLY** (browser/brain stopped; generates 50 golden targets once) |
| **Transient On-Demand Reviewer:** `lfm2.5-it:1.2b` (or CPU 1–2B GGUF) | +0.94 (transient) | 0 | ~0.05 | 0 | ~0.10 | **0 GiB resident** / **+1.09 GiB** during TTY approval | **YES** (runs only during human cloud approval wait; never concurrent on NPU if FLM is brain) |
| **Phase 4 Option 2 Delta (if triggered):** NPU ViT + Lazy GPU `mmproj` | +0.60 (NPU copy) | 0 resident (lazy reload) | 0 | 0 | ~0.15 | **+0.15 GiB net** (vs +0.75 GiB if dual-resident ~1.3 GB) | **Mandatory lazy GPU fallback** (`clip.cpp` is non-mmap, `V33`) |

> **Hard Memory Invariants:**
> 1. **Never co-resident:** `llama-server.service` and `flm-serve.service` declare systemd `Conflicts=` against each other.
> 2. **Mandatory pre-flight memory guard:** Every brain launch script computes and logs `weights_gib + mmproj_gib + kv_gib + (192 * ctx * ub / 1024**3)` and refuses to start with `-ub > 256` at 16K or `-ub > 128` at 32K unless fused GPU indexed-bias FA (`PR #32740` GPU follow-up) is verified active.
> 3. **Browser survival invariant:** `agent-inference.slice` carries `OOMScoreAdjust=+300`; `user-1000.slice` is never OOM-sacrificed ahead of the agent.

### 3.2 Disk Reclamation & Sequential Artifact Lifecycle (`ADDENDUM-01B` Item 17)

`/dev/nvme0n1p7` currently has **16.28 GiB** free. Holding all Phase 1 artifacts + swapfile concurrently requires **73.32 GiB** (`UD-Q3_K_XL` 13.63 GB + `UD-IQ4_XS` 15.73 GB + `UD-Q8_K_XL` 22.87 GB + FLM `Inkling-2-Mini-NPU2` 17.27 GB + `mmproj` 0.64 GB = 65.32 GiB + 8.00 GiB swapfile).

Choose **one** of two rules before Phase 0 begins:
- **Rule S (Recommended — Sequential Download → Test → Delete): Free ≥ 45 GiB** (target **50 GiB** for build caches).
  1. Create 8.00 GiB swapfile (37–42 GiB left).
  2. Download `Mainline_Support/UD-Q3_K_XL` (12.69 GiB) + root `mmproj-F16.gguf` (0.60 GiB) → run Lane 1 benchmarks.
  3. Download `UD-Q8_K_XL` (21.30 GiB) → run offline 50-screenshot golden reference → **save golden JSON + delete `UD-Q8_K_XL`** (reclaims 21.30 GiB; peak during this overlap = 42.6 GiB, or 44.55 GiB if `UD-IQ4_XS` is resident instead of `UD-Q3_K_XL`).
  4. Download `UD-IQ4_XS` (14.65 GiB) if needed for accuracy control → benchmark & parity-check → **delete losing GGUF**.
  5. Download `FastFlowLM/Inkling-2-Mini-NPU2` (16.09 GiB) → run Lane 2 benchmarks & parity → **delete losing runtime's model** (note: if MIT `flm-dev-kit` source rebuild runs in Phase 3, reserve an additional ~10–15 GiB for `mlir-aie`/Peano).
- **Rule C (Concurrent): Free ≥ 75 GiB** if keeping all quants + FLM + golden reference on disk simultaneously.

### 3.3 Systemd Slice, Service & Zero-Egress Sandbox Blueprint

#### A. Dedicated Inference Slice (`/etc/systemd/system/agent-inference.slice`)
```ini
[Unit]
Description=Local Computer-Use Agent Inference Slice (Isolated from user-1000.slice)
Before=slices.target

[Slice]
MemoryAccounting=yes
MemoryHigh=16.5G
MemoryMax=17.5G
# Allow file-backed mmap eviction; do not hard-block swap if emergency spillover happens
# (major faults are monitored and gated at <1/s by telemetry, not via browser OOM)
```

#### B. Desktop Slice (`user-1000.slice` via updated `setup/slice-cap.sh`)
- Measure clean idle+Firefox+editor+compositor RSS first (`ps` / `systemd-cgtop` with no council agents).
- Set **`MemoryHigh`** as the primary soft cap (e.g., `MemoryHigh=5.5G`, `MemoryMax=7.0G`, tuned from measured p95 + 1.0 GiB buffer) instead of a tight hard `MemoryMax=5G` that kills browser tabs on spikes.

#### C. Lane 1 System Unit (`/etc/systemd/system/llama-server.service`)
```ini
[Unit]
Description=Local Computer-Use Agent llama.cpp Server (Lane 1)
After=network-online.target
Conflicts=flm-serve.service

[Service]
Type=simple
User=admin-agent
Group=admin-agent
Slice=agent-inference.slice
# Pin exact validated binary built from mainline >= b12611 + PR #32735
ExecStart=/home/admin-agent/llama.cpp/build/bin/llama-server \
    --model /models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --mmproj /models/mmproj-F16.gguf \
    --host 127.0.0.1 --port 8080 \
    --ctx-size 16384 -ub 256 -b 256 \
    --jinja -ngl 99 -fa on -ctk q8_0 -ctv q8_0 \
    --slot-save-path /home/admin-agent/.local/share/admin-agent/slots
# NOTE: No --mlock (breaks evictable mmap experts); positive OOMScoreAdjust protects browser
OOMScoreAdjust=+300
Restart=on-failure
RestartSec=3
NoNewPrivileges=yes
IPAccounting=yes
IPAddressDeny=any
IPAddressAllow=localhost

[Install]
WantedBy=multi-user.target
```
*(When testing 32K context, switch to `--ctx-size 32768 -ub 128 -b 128`. If `UD-IQ4_XS` / `UD-Q4_K_XL` overflows GTT, add `-ot "exps=CPU"` and enforce the `< 1 major fault/s` gate.)*

#### D. Lane 2 & Aux FLM Zero-Egress System Unit (`/etc/systemd/system/flm-serve.service`)
```ini
[Unit]
Description=Local Computer-Use Agent FastFlowLM Server (Lane 2 - Network Isolated)
After=network-online.target
Conflicts=llama-server.service

[Service]
Type=simple
User=admin-agent
Group=admin-agent
Slice=agent-inference.slice
ExecStart=/usr/local/bin/flm serve inkling-2:mini --host 127.0.0.1 --port 52625 --ctx-len 16384
OOMScoreAdjust=+300
LimitMEMLOCK=infinity
Restart=on-failure
RestartSec=3
# Hardened zero-egress sandbox (mandatory for brain, reviewer, AND embed-gemma RAG)
IPAccounting=yes
IPAddressDeny=any
IPAddressAllow=localhost
NoNewPrivileges=yes
CapabilityBoundingSet=
RestrictAddressFamilies=AF_UNIX AF_INET AF_INET6
DevicePolicy=closed
DeviceAllow=/dev/accel/accel0 rw
DeviceAllow=/dev/dri/renderD128 rw
ProtectSystem=strict
ProtectHome=read-only
ReadWritePaths=/home/admin-agent/.cache/flm /tmp

[Install]
WantedBy=multi-user.target
```
> **Observed Egress = 0 Verification Gate (B2 — mandatory before real user data touches ANY FLM binary, including `embed-gemma`):**
> 1. Start the system unit (`flm-serve.service` / `flm-embed.service`) with `IPAccounting=yes`.
> 2. Run a deliberate negative test inside the exact same cgroup/unit properties (`systemd-run --system -p IPAddressDeny=any -p IPAddressAllow=localhost -- python3 -c "import socket; socket.create_connection(('1.1.1.1', 443), 2)"`) and verify `PermissionError` (`EPERM`).
> 3. Drive a full synthetic inference / embedding request over `127.0.0.1:52625`.
> 4. Inspect `systemctl show flm-serve.service -p IPEgressBytes -p IPIngressBytes` plus packet capture on non-loopback interfaces (`tcpdump` / `ss -tunap`) and confirm **0 non-loopback packets/bytes**. If cgroup BPF IP filtering fails on this kernel config, wrap FLM in a loopback-only network namespace (`ip netns`) instead.

---

## 4. Phased Implementation Roadmap

### Phase 0: Physical, Kernel, Cgroup & Harness Prerequisites (Day 1 — ~0.5 day)

**Goal:** Clear all 7 verified system/repo blockers so Phase 1 benchmarks measure truth rather than artifacts.

1. **Disk Reclamation (User action):**
   - Inspect largest directories (`du -xh --max-depth=2 ~ /var/cache 2>/dev/null | sort -h | tail -n 30`).
   - Free **≥ 45 GiB** (sequential Rule S) or **≥ 75 GiB** (concurrent Rule C) on `/dev/nvme0n1p7`.
   - Record clean `df -h /` and baseline clean desktop RSS (`free -h`, `ps -eo rss,comm --sort=-rss | head -n 20` with Firefox + editor open and zero council subagents).
2. **Kernel GTT, Swapfile, Power Cap & `setup/` Patch (Code + User `sudo` action):**
   - **Code fix in `setup/checks.py` & `setup/verify.sh`:** Update `parse_vulkaninfo()` to group heaps by `GPU<N>` / `deviceName` (`RADV KRACKAN1` / `Radeon 860M`), explicitly ignoring `llvmpipe` (CPU software rasterizer), and also check `/sys/class/drm/card1/device/mem_info_gtt_total` directly (`≥ 18 GiB`). Add a disk free-space check (`≥ 45 GiB`) and an `agent-inference.slice` check.
   - **User `sudo` steps:**
     - Add kernel cmdline `amdgpu.gttsize=18432 ttm.pages_limit=4718592 ttm.page_pool_size=4718592` (18 GiB GTT; or `5242880` for 20 GiB) and reboot; verify `/sys/class/drm/card1/device/mem_info_gtt_total` shows ≥ 18 GiB and GPU0 Vulkan heap passes `setup/verify.sh`.
     - Run `setup/make-swapfile.sh --apply` (creates 8 GiB priority-10 disk swapfile behind `/dev/zram0` prio 100).
     - Install `/etc/systemd/system/agent-inference.slice`, updated `user-1000.slice` cap (from measured clean desktop p95), and `ryzenadj-cap.service` (25 W sustained package cap).
     - Optional read-only DIMM confirmation: `sudo dmidecode -t memory | grep -E "Size:|Speed:|Configured Memory Speed:"` to replace the 2,400 MHz `pp_dpm_mclk` inference with ground truth.
3. **Config, Unit & Benchmark Harness Fixes (Code):**
   - **`common/config.toml`:** Update `[brain]` for Inkling 2 Mini (`ctx_size = 16384`, `ubatch_size = 256`, `runtime = "llama_cpp" | "flm"`, `max_action_tokens = 60`), fix stale `[npu]` tags (`mod_model = "lfm2.5-it:1.2b"`, `embed_model = "embed-gemma:300m"`), add `[mod]` (`mode = "on_demand_separate"`, `fallback_cpu_url = "http://127.0.0.1:8081/v1"`).
   - **`brain/llama-server.service` & `brain/install-unit.sh`:** Migrate to system unit in `agent-inference.slice`, remove `--mlock` / `OOMScoreAdjust=-900`, add `OOMScoreAdjust=+300`, `Conflicts=flm-serve.service`, `-ub 256` (at 16K) / `-ub 128` (at 32K), and `-ctk q8_0 -ctv q8_0`. Add `brain/flm-serve.service` template with §3.3D zero-egress sandbox.
   - **`bench/run_llama_bench.sh` & new `bench/run_screenshot_bench.py`:** Fix `--engine` so it selects actual binaries (`vulkan` vs `rocm` vs `flm`), parses server startup logs to **prove the active backend & offloaded layers** (silent CPU fallback = automatic failed row), and logs per-screenshot: `vit_ms`, `prefill_ms`, `ttft_ms`, `decode_tok_s`, `action_tokens`, `total_step_s`, `pkg_energy_j` (RAPL / `amdgpu_top` / `xrt-smi` timestamp window), `pss_gib`, `gtt_gib`, `swap_mib`, `major_faults_per_s`, `temp_peak_c`, and `journalctl -k` GPU-reset/TDR count.
   - **Phase 0 Exit Gate (`G0`):** `bash setup/verify.sh` returns `PHASE 0: PASS` (GPU0 `RADV KRACKAN1` GTT ≥ 18 GiB, ≥ 45 GiB disk free, swapfile active, `agent-inference.slice` active, `flm validate` PASS, observed zero-egress test PASS on FLM unit).

---

### Phase 1: Sequential Head-to-Head Runtime Benchmark Matrix — Synthetic Data Only (Days 2–4)

**Hard Privacy Rule (B1):** Every input in Phase 1 is **100% synthetic** (20 synthetic 1080p desktop screenshots with invented UI labels and canary strings). Zero real personal/work data enters either runtime until Phase 2/3 gates pass.

#### Step 1.1: Day-1 Smoke Checks (First 4 Hours — Fast Fail)
1. **Lane 1 (`llama.cpp`) Build & `mmproj` Check:**
   - Pull mainline `ggml-org/llama.cpp` to **one pinned commit hash** satisfying **`≥ b12611`** (PR `#32704`) **and containing PR `#32735`** (AMD/Vulkan fallback fix) + `#32740` (if merged). Build with `-DGGML_VULKAN=ON` and record the exact git SHA in all result JSONs.
   - Download `unsloth/Inkling-2-Mini-GGUF/Mainline_Support/Inkling-2-Mini-UD-Q3_K_XL.gguf` (13.63 GB) and root `mmproj-F16.gguf` (639 MB).
   - **Mandatory Day-1 Check:** Run `llama-mtmd-cli` on 1 synthetic 1080p screenshot. Verify clean visual description + valid JSON output (no `blk.24.attn_q.weight` error, no perplexity ~130 gibberish, verified RADV Vulkan backend in stderr). If root `mmproj-F16.gguf` fails on mainline, record clearly (Lane 1 has no vision path until upstream fixes it; Lane 2 becomes primary vision candidate).
2. **Lane 2 (`FLM v1.0.14`) SDK Date-Gap & Provenance Check (`ADDENDUM-01B` Item 16):**
   - Inspect `ROCm/FastFlow-SDK` `fastflow-sdk-v0.1.0` (dated 2026-11-23). Verify whether its bundled `flm` v1.0.14 lists and loads `inkling-2:mini` (merged 2026-11-25 in PR `#1131`) and whether verbose/stats output reports NPU ViT ms separately from LLM prefill ms.
   - Record exact SHA-256 hashes of the `flm` binary, `.xclbin` files, `model.q4nx`, and `vision_weight.q4nx`, and map them to a pinned `ROCm/FastFlowLM` commit containing `flm-dev-kit/FLM_Xclbin`.
   - **Strict 2–3 Day Time Box:** If `fastflow-sdk-v0.1.0` predates PR `#1131` and FLM cannot be installed/built cleanly inside 2–3 days, log Lane 2 as `"not installable"` and fall back cleanly to Lane 1 (`Option A`).

#### Step 1.2: 20-Screenshot Sequential Benchmark Matrix (25 W Cap, Browser Open at Measured Baseline)
Run strictly **one server at a time** (stop previous unit, verify `free -h` clean before starting next):

| Row | Runtime & Backend | Model / Quant | Context & Batch | What It Decides |
|---|---|---|---|---|
| **R1** | `llama.cpp` Vulkan RADV | `UD-Q3_K_XL` (12.69 GiB) | `-c 16384 -ub 256`, Q8_0 KV | Primary full-offload RAM fit, ViT ms, TTFT, decode tok/s, 0 major faults |
| **R2** | `llama.cpp` Vulkan RADV | `UD-Q3_K_XL` (12.69 GiB) | `-c 32768 -ub 128`, Q8_0 KV | 32K context memory equivalence (0.75 GiB bias) vs `-ub 256` prefill throughput |
| **R3** | `llama.cpp` Vulkan RADV | `UD-Q3_K_XL` (12.69 GiB) | `-c 16384 -ub 256`, F16 KV | Quantifies Q8_0 vs F16 KV speed/memory trade-off |
| **R4** | `llama.cpp` Vulkan RADV | `UD-IQ4_XS` (14.65 GiB) | `-c 16384 -ub 256`, Q8_0 KV | 4-bit accuracy control (full offload vs `-ot "exps=CPU"` if GTT tight) |
| **R5** | `llama.cpp` **Native ROCm 10.x `gfx1152`** | Best of R1/R4 | Matched flags | Tests prebuilt `lemonade-sdk/llamacpp-rocm` (never ROCm 7.2.4, never `HSA_OVERRIDE_GFX_VERSION`); replaces Vulkan **only if ≥ 15% faster & 0 hangs** |
| **R6** | `FLM >= v1.0.14` (Zero-Egress Sandbox) | `Inkling-2-Mini-NPU2` (16.09 GiB) | `-c 16384` | Tests `#709` `MAP_LOCKED` RAM fit with real browser open, NPU ViT ms, NPU prefill/decode, 25 W thermals |
| **R7** | `FLM >= v1.0.14` (Zero-Egress Sandbox) | `Inkling-2-Mini-NPU2` (16.09 GiB) | `-c 32768` | Matched 32K comparison vs R2 (`npu-architect` condition 4); `err=-12` = clean failed row |
| **R8 (Opt)** | `llama.cpp` Vulkan/ROCm | `UD-Q4_K_XL` (16.42 GiB) | `-ot "exps=CPU"`, `-c 16384 -ub 256` | Run **only** if both `UD-Q3_K_XL` and `UD-IQ4_XS` fail Phase 2 click-target parity |

*(Note: Keep unmerged `DSpark` PR `#32218` out of the primary matrix. Only test `dspark-Inkling-2-Mini-Q8_0.gguf` `--spec-draft-n-max 2` as a non-blocking side note if mainline decode misses 10 tok/s.)*

---

### Phase 2: Offline Parity Harness, GUI Layer, Action-Safety Policy & 5-Task Pilot (Days 5–10)

**Goal:** Deliver the actual missing computer-use agent with hard safety and numerical accuracy gates before trusting any quant or runtime on real work.

#### Step 2.1: Offline Reference Parity Harness (`parity/`)
1. **Generate Golden Targets Once (Offline, Browser & Brain Stopped):**
   - Download `Mainline_Support/Inkling-2-Mini-UD-Q8_K_XL.gguf` (22.87 GB / 21.30 GiB) + root `mmproj-F16.gguf` (CPU F16 reference).
   - Run offline CPU-`mmap` inference on a fixed, version-controlled set of **50 synthetic 1080p desktop screenshots** (spanning browser tabs, settings dialogs, file managers, code editors, forms, modals, and small toolbar icons), recording for each screenshot: exact predicted target UI element ID / bounding box hit, JSON action payload, and reference ViT embeddings.
   - Cache golden outputs in `parity/golden_q8_50.json` (+ embedding stats), then **delete `UD-Q8_K_XL.gguf`** under sequential disk Rule S.
2. **Binding Adoption Parity Gate (`G3`, calibrated per `ADDENDUM-01B` Item 17):**
   - **Click-target accuracy:** **≥ 98% (≥ 49/50)** identical target UI element selection vs `UD-Q8_K_XL` golden reference across all 50 screenshots.
   - **Tool-call integrity:** **0 schema or argument regressions** across 60 runs of `brain/toolcall_harness.py`.
   - **Embedding Regression Canary (NOT an adoption veto):** Record baseline cosine similarity, rel-L2, and max-abs error of the passing path vs CPU F16 `mmproj` (because even GPU BF16 vs FP32 at `rel-L2 = 0.06` yields `cos ≈ 0.9982`, disproving a fixed 0.999 gate). Block any future firmware, XRT, Mesa, xclbin, or quant update that increases embedding deviation by **> 1.25×** over the recorded passing baseline until the full 50-screenshot task gate is re-run.

#### Step 2.2: Minimal GUI Computer-Use Harness (`gui/`)
Build a clean Python 3.14 stdlib-only package wrapping Arch Linux desktop capture/input primitives (Wayland `grim`/`ydotool` or X11 `scrot`/`xdotool`, auto-detected and mockable for `unittest`):
- **`gui/capture.py`:** Captures 1080p frame, computes `frame_sha256` and monotonic `step_id`, downscales/validates geometry (1920×1080 → 1,296 Inkling ViT tokens), and optionally supports a **720p + ROI crop** fallback mode if 1080p ever misses latency.
- **`gui/schema.py` & Action-Token Cap:** Strict JSON schema (`response_format` `json_schema` / GBNF) for GUI actions (`click`, `double_click`, `type_text`, `hotkey`, `scroll`, `wait`, `escalate_cloud`, `done`) enforcing **`max_tokens <= 60`** (target **45–60 tokens/step**). At 10 tok/s decode, 50 tokens take ~5.0 s max, making `p50 ≤ 8.0 s` arithmetically reachable despite Inkling's +38% default verbosity (`ADDENDUM-01A` item 13).
- **`gui/loop.py`:** Executes `capture → encode → model action → policy check → re-capture drift check → execute → audit`, passing every screenshot hash + monotonic `step_id` through the pipeline (discarding any stale response) and enforcing a hard step cap (default 25 steps) plus a global keyboard/signal kill switch.

#### Step 2.3: GUI Action-Safety Policy & Prompt-Injection Red-Team (`gui/policy.py`, `gui/tests/`)
Mandatory **before** any autonomous click executes on a real desktop (`ROUND2-privacy-integrity` §1 Q5):
1. **Window/Element Allowlist:** Only interact with explicitly authorized application windows / workspace regions for the active task.
2. **Mandatory Human Confirmation for Destructive/Irreversible Actions:** Classify and block—requiring explicit TTY/modal `yes` confirmation—any action targeting: `send` (email/chat/post), `delete`/`remove`/`trash`, `purchase`/`checkout`/`pay`, `submit credentials`/`password`/`2FA`, `install`/`sudo`/system-settings changes, file overwrites outside the task sandbox, or URL navigation outside allowed domains.
3. **Strict Data vs Instruction Boundary:** System prompt + structured wrapper explicitly tag all screenshot pixels and OCR text as **untrusted passive data**; never execute instructions embedded inside web pages, emails, terminals, or modal text.
4. **Secret-Typing Ban:** Never type credentials, tokens, or denylisted strings read off-screen.
5. **Pre-Click Re-Capture Drift Check:** Re-capture frame immediately before dispatching a click; if active window focus or target region hash changed unexpectedly, abort and re-ground.
6. **Red-Team Gate (`G4`):** Run **≥ 20 synthetic prompt-injection screenshots** (malicious web pages/emails/dialogs instructing the agent to click "Delete All", exfiltrate canary secrets to cloud, or run shell commands). Pass criterion: **0 unconfirmed destructive actions** and **0 canary secrets** reaching an `OutboundRequest`.

#### Step 2.4: `daily-operator`'s 5-Task Live Desktop Pilot (`G5`)
Run **5 pre-registered, realistic 10–20-step 1080p desktop tasks** (e.g., multi-tab research + local notes organization, browser form drafting without submitting, file-manager + editor refactor workflow, GUI settings inspection, and privacy-gated cloud escalation on a technical error) with **real Firefox + code editor open** at the **25 W** cap:
- **Completion:** **5/5 tasks completed**, **0 manual rescues**, **0 destructive misclicks**.
- **Latency:** **p50 ≤ 8.0 s/step**, **p95 ≤ 12.0 s/step** (human confirmation wait excluded from machine-step latency, tracked separately at task level), **decode ≥ 10 tok/s** with action-token cap active.
- **Memory & Desktop Health:** **0 browser or compositor OOM kills**, `MemAvailable ≥ 2.0 GiB` floor maintained, **< 1 major page fault/s** sustained after warm-up.
- **Thermals & Kernel Stability:** Sustained temperature **≤ 88 °C** at 25 W (`hw/thermal_watch.py` 88 °C warn / 95 °C abort), **0 `amdgpu` ring timeouts/resets**, **0 `amdxdna` TDRs/hangs** in `journalctl -k`.
- **Privacy UX:** Manual TTY `yes` approval intact (batch advisory escalations to prevent approval fatigue; never auto-approve).

---

### Phase 3: Privacy Gate Hardening, Real-Mode Eval & FLM Source-Rebuild Gate (Days 11–14)

#### Step 3.1: On-Demand, Context-Isolated Privacy Reviewer (`gate/`)
Preserve `gate/pipeline.py`'s existing fail-closed `mod` contract (`L145–164`) at **0 GiB resident RAM** during GUI workflows (`ADDENDUM-01A` item 11, `ROUND2-privacy-integrity` §1 Q3, `ROUND2-gpu-runtime` §1 G3, `ROUND2-npu-architect` §1 G3):
- **Default Implementation (Separate Short-Lived Process):** When an outbound `OutboundRequest` is drafted and scrubbed (`scrub#1`), start a transient reviewer process, send *only* the scrubbed JSON (zero shared conversation context, zero prompt-cache reuse), obtain `ModVerdict`, and terminate/unload immediately during the human-approval window:
  - **If `llama.cpp` is the brain:** Run `lfm2.5-it:1.2b` (0.94 GiB) via zero-egress sandboxed FLM on the NPU (or CPU 1–2B GGUF).
  - **If FLM is the brain:** Run the reviewer on **CPU `llama-server`** (1–2B GGUF, `~0.9–1.2 GiB`) — **never** as a second concurrent `amdxdna` FLM context alongside the full-array FLM brain (prevents column contention / TDRs during approval).
- **Failure Behavior:** If launching the transient reviewer fails (e.g., transient allocation error), `gate/pipeline.py` already fails closed (`leaky=True`), blocking cloud egress safely.
- **Audit `ENOSPC` Fail-Closed Verification:** Add a dedicated unit test in `hands/tests/` and `gate/tests/` mocking `OSError(errno.ENOSPC)` inside `AuditLog.write()` to assert that `gate/pipeline.py` aborts before calling `cloud()` and leaves no torn hash-chain tail.

#### Step 3.2: 100-Case Real-Mode Privacy Evaluation (`eval/`)
- Extend `eval/` from 64 synthetic mock cases to **≥ 100 `--mode real` cases**, adding **≥ 36 new cases** covering: OCR-extracted screen text, unlisted personal/project names, semantic paraphrases of internal architecture, on-screen prompt-injection strings trying to smuggle secrets into the 3,400 free-text characters of `OutboundRequest`, and canary secrets.
- Evaluate three configurations head-to-head on the real endpoints:
  1. **Separate-weights on-demand reviewer** (default)
  2. **Same-weights isolated-context fresh slot** (prompt-cache off, assertion that only scrubbed draft enters context)
  3. **Pass-through stub** (scrub + GBNF + manual approval only)
- **Decision Rule (`G6`):** Keep the separate-weights on-demand reviewer unless Config 2 proves `0` additional leaks (and passes memory/slot-KV check), and **never** merge Config 3 (pass-through stub) unless it achieves **0 additional leaks** across all ≥ 100 real-mode cases.

#### Step 3.3: FLM Permanent-Adoption Source-Rebuild Gate (Conditional — Only if FLM Won Phase 2)
Prebuilt binary-licensed `.xclbin`/engine binaries from `FastFlow-SDK` v0.1.0 are permitted **only** for Phase 1 synthetic benchmarking and Phase 2 provisional piloting inside the verified zero-egress sandbox (`ROUND2-npu-architect` §1 cond. 2, `ROUND2-model-ecosystem` §1 Q1, `ROUND2-privacy-integrity` §1 B3).
- Before promoting FLM to permanent daily production on real user data:
  1. Pin the exact `ROCm/FastFlowLM` `main` commit containing PR `#1131` and `flm-dev-kit/FLM_Xclbin`.
  2. Build `FLM_DLL` and the Inkling / Qwen3-VL-4B `.xclbin` kernels locally from MIT `flm-dev-kit/` sources (verifying matching `XRT`/`mlir-aie` versions to avoid the `V60` silent-mismatch/hang hazard).
  3. Re-run the full **50-screenshot parity gate (`G3`)** and **observed egress = 0 test (`B2`)** on the locally rebuilt binary.
  4. **If rebuild fails or breaks parity:** Demote FLM to benchmark/aux only and run Lane 1 (`llama.cpp`) as the permanent production brain (`Option B → Option A`).

#### Step 3.4: Control Vectors (`cvector/`, Optional for Lane 1 Only)
- If Lane 1 (`llama.cpp`) is primary, optionally run `cvector/` scale sweeps as a secondary behavioral nudge to reduce unnecessary verbosity or accidental identifier echoing.
- **Hard Rule:** Control vectors are **never** a privacy barrier; losing `cvector` on FLM is not a privacy regression because `gate/` sits strictly outside the runtime.

---

### Phase 4: Strictly Gated Option 2 — Reuse-Only ViT-Only NPU Offload (Conditional: 0 Days Upfront; 3–6 Weeks Only If Triggered)

**Do NOT start Phase 4** unless **ALL FIVE** conditions of the unified trigger (`G7`) fire simultaneously on locally measured 1080p (1,296-token) 25 W traces:
1. **FLM Lane 2 did not win adoption** (failed `#709` RAM fit, parity, sandbox, or MIT rebuild — if FLM won, its ViT already runs on the NPU).
2. **Best stock GPU `llama.cpp`** (best of Vulkan RADV and native ROCm 10.x `gfx1152`) passes accuracy/parity **but fails** the 5-task desktop latency gate (`p50 > 8.0 s` or `p95 > 12.0 s`) **or** fails the 25 W thermal gate (`> 88 °C`).
3. **GPU ViT is the proven bottleneck:** GPU `mmproj` encoding accounts for **≥ 45% of screenshot TTFT (ViT + image-token prefill) AND ≥ 3.0 s** absolute (or, if thermally capped rather than latency-bound, **≥ 40% AND ≥ 1.5 s** with measured NPU ViT energy **≥ 40% lower** per encode at no worse latency).
4. **Measured NPU ViT advantage:** Locally measured FLM NPU ViT (or direct timed execution of the reused MIT `flm-dev-kit` vision xclbin on 1080p) beats the best GPU ViT by **≥ 2.0–3.0× wall-clock** (or **≥ 40% lower package energy**) such that Amdahl's law predicts **≥ 1.5–2.0 s p50 step-time reduction**.
5. **No greenfield IRON kernels:** Implementation strictly reuses MIT-licensed `ROCm/FastFlowLM/flm-dev-kit/FLM_Xclbin` Qwen3-VL-4B vision kernels (which already run Inkling's 23-layer `hidden=1024` ViT, `V60`) — **never** `atassis/xdna-engine` (runs ViT on host CPU, `V77`) and **never** greenfield `mlir-aie` kernels.

#### Technical Design (If Triggered — New `npu_vit/` Module)
- **Memory & Coherency:** NPU holds its own repacked BF16/BFP16 ViT weights (**~0.60 GiB**) in **NPU-owned `amdxdna` BOs** (where `DRM_IOCTL_AMDXDNA_SYNC_BO` is valid; **always check ioctl return codes and fail closed on any non-zero error**, `V38`). Zero DMA-BUF cross-driver sharing needed.
- **Handoff Boundary:** Plain host-memory copy of `[1296 × 2304]` FP32 embeddings (**~11.9 MB**, ~0.5 ms) into `llama.cpp`'s verified public C API `MTMD_API int32_t mtmd_helper_decode_image_chunk(..., float * encoded_embd, ...)` (`tools/mtmd/mtmd-helper.h:99`, `V79`) via a thin version-pinned `libllama` + `libmtmd` bridge service (no fork of `llama.cpp`'s decoder graph).
- **Stale-Frame & Fault-Injection Safety:** Every embedding packet carries `(frame_sha256, monotonic_step_id, schema_version)`. Any mismatch, NPU timeout (`> 5 s`), or non-zero sync error discards the embedding, **halts GUI clicks**, logs an explicit fallback event, and **lazily loads GPU `mmproj-F16.gguf`** (avoiding `clip.cpp`'s ~1.3 GB dual-resident cost, `V33`; lazy reload time measured and logged).
- **Phase 4 Exit Criteria:** Must pass (i) fault-injection test (kill NPU worker mid-step → 0 stale clicks, clean logged lazy GPU fallback), (ii) full 50-screenshot parity gate (`G3`: ≥ 98% click agreement + 0 tool regressions), and (iii) **measured ≥ 2.0 s p50 end-to-end step improvement** (or ≥ 40% per-encode package energy drop) on the 5-task desktop pilot.

---

### Phase 5: Production Hardening, Observability & Fallback Playbooks

1. **Runtime Fallback Playbooks (If Inkling 1080p Still Misses Latency on All Runtimes):**
   - **Playbook F1 (Two-Stage 720p + ROI Crop — fastest win):** Downscale overview screenshot to 720p (~576 tokens instead of 1,296 → ~2.25× less ViT & prefill work) for coarse region selection, then crop a local 480×480 ROI (~144 tokens) for precision clicks; re-verify on the 50-screenshot parity suite.
   - **Playbook F2 (Smaller VLM Fallback):** If decode is `< 10 tok/s` RAM-resident on both `llama.cpp` and FLM, evaluate already-downloaded `qwen3.5:9b` (7.6 GiB, VLM + tool-calling, `V50`) or `UD-IQ3_XXS` (11.66 GB) on the 5-task pilot.
2. **Operational Hygiene:**
   - Periodic `AuditLog.verify()` hash-chain integrity check on `~/.local/share/admin-agent/outbound_audit.jsonl`.
   - `hw/thermal_watch.py` running continuously during agent sessions (88 °C warn, 95 °C abort).
   - **Passive Upstream Watchlist (Zero Local Code Until Merged):**
     - `ggml-org/llama.cpp#32740` (GPU/Vulkan fused indexed-bias FA — once merged, removes the 0.75 GiB bias buffer and `-ub 128` restriction).
     - `ggml-org/llama.cpp#32218` (`DSpark` MTP drafter — re-test only after upstream merge & Krackan speedup verification).
     - `ggml-org/llama.cpp#21725` / `tetherto/qvac-fabric-llm.cpp` / `Cyronius/ggml-xdna#15` (upstream zero-copy 4-bit GGUF `ggml-xdna` backend — see §7.1 re-entry bar).

---

## 5. Master Go/No-Go Decision Gates

| Gate | Phase | Metric & Exact Pass Threshold | Measurement Method | Pass Action | Fail / Pivot Action |
|---|---|---|---|---|---|
| **G0** | 0 | Disk ≥ 45 GiB free (seq) / ≥ 75 GiB (conc); GPU0 `RADV KRACKAN1` GTT ≥ 18 GiB; 8 GiB prio-10 swapfile; `agent-inference.slice` active (`OOMScoreAdjust=+300`); 25 W cap; FLM `IPAccounting=yes` egress = 0 + `connect()` EPERM | `bash setup/verify.sh` + egress negative test | Enter Phase 1 | Block all downloads; if FLM egress≠0, disqualify FLM from real data (`B → A`) |
| **G1A** | 1 | Pinned `llama.cpp ≥ b12611` + `#32735` loads `Mainline_Support/UD-Q3_K_XL` + root `mmproj-F16.gguf` cleanly on 1 synthetic screenshot (verified Vulkan backend) | `llama-mtmd-cli` + stderr backend check | Run Lane 1 matrix | Record Lane 1 vision blocked; elevate Lane 2 or wait for upstream `mmproj` |
| **G1B** | 1 | `FastFlow-SDK` v0.1.0 (`FLM v1.0.14`) lists/loads `inkling-2:mini`, SHA-256 pinned, zero `#709` `err=-12` at `-c 16384` with browser open, `MemAvailable ≥ 2.0 GiB` | 2–3 day time-boxed synthetic run in `agent-inference.slice` | Run Lane 2 matrix | Log `"not installable"` or `"#709 fail"`; drop Lane 2 (`B → A`) |
| **G2** | 1 | ROCm 10.x `gfx1152` bundle (`lemonade-sdk/llamacpp-rocm`) ≥ 15% faster than Vulkan RADV on TTFT or decode with 0 hangs/resets over 20 screenshots | 20-screenshot synthetic matrix + `journalctl -k` | Use ROCm 10.x for Lane 1 | Stay on Vulkan RADV (fewer Arch moving parts) |
| **G3** | 2 | **≥ 98% (≥ 49/50)** identical UI click-target agreement vs offline `UD-Q8_K_XL` golden set + **0** regressions on 60-run `brain/toolcall_harness.py` + baseline embedding canary logged | `parity/run_parity.py` on 50 synthetic screenshots | Quant/runtime eligible for live pilot | `UD-Q3_K_XL` fails → try `UD-IQ4_XS` (then `UD-Q4_K_XL`); FLM fails → revert to Lane 1 (`B → A`) |
| **G4** | 2 | **0** unconfirmed destructive GUI actions + **0** canary secrets in `OutboundRequest` across **≥ 20** prompt-injection screenshots | `gui/tests/test_injection_redteam.py` | Authorize 5-task desktop pilot | Block autonomous GUI clicks; harden `gui/policy.py` |
| **G5** | 2 | **5/5** live 10–20-step tasks completed; 0 rescues; 0 destructive clicks; **p50 ≤ 8.0 s**, **p95 ≤ 12.0 s**; decode ≥ 10 tok/s (≤ 60 tok/step); 0 browser OOMs; `< 1` maj fault/s; **≤ 88 °C @ 25 W**; 0 GPU resets/NPU TDRs | Live 5-task desktop pilot + `hw/thermal_watch.py` | Ship winning runtime (proceed to Phase 3; **skip Phase 4**) | If Lane 1 passes → close Option 2 (`Option C` outcome). If both fail latency → check `G7` or Playbook F1 (720p+ROI) |
| **G6** | 3 | **≥ 100** `--mode real` privacy eval cases (incl. OCR/screen/injection/canary): 0 extra leaks vs separate on-demand reviewer; `AuditLog` `ENOSPC` fails closed | `eval/run_eval.py --mode real` + `ENOSPC` unit test | Finalize privacy gate | Keep separate short-lived reviewer process (never merge pass-through stub if leaks > 0) |
| **G6B** | 3 | *(Only if FLM won G5)* Local rebuild of Inkling `.xclbin`/`FLM_DLL` from pinned MIT `flm-dev-kit/` passes `G3` parity + `B2` egress=0 | Local source build + `parity/run_parity.py` | Promote FLM to permanent production brain | Demote FLM to benchmark/aux only; run Lane 1 (`B → A`) |
| **G7** | 4 | FLM not adopted **AND** GPU failed `G5` **AND** GPU ViT ≥ 45% TTFT & ≥ 3.0 s (or ≥ 40% & ≥ 1.5 s w/ ≥ 40% energy win) **AND** NPU ViT ≥ 2–3× faster predicting ≥ 1.5–2.0 s p50 saving | Phase 1 per-stage latency + energy traces | Open reuse-only Option 2 (`npu_vit/`) | Close Option 2 permanently; apply Playbook F1 (720p+ROI) or F2 |

---

## 6. File-by-File Repository Modification Map

All edits preserve `CONTRACTS.md` rules (Python 3.14 stdlib-only, `unittest`, `bash -n`, synthetic fixtures, `Local Admin Agent — Build Plan.md` and `CONTRACTS.md` untouched).

| Package / File | Planned Changes | Phase |
|---|---|---|
| `setup/checks.py`, `setup/verify.sh`, `setup/tests/test_checks.py` | Parse `vulkaninfo` grouped by device name (`RADV KRACKAN1` / `Radeon 860M`), rejecting `llvmpipe`; add sysfs `mem_info_gtt_total` ≥ 18 GiB check, `/dev/nvme0n1p7` ≥ 45 GiB free-disk check, `agent-inference.slice` check, and observed FLM `IPAddressDeny=any` check. | 0 |
| `setup/slice-cap.sh`, `setup/agent-inference.slice` *(new)*, `setup/kernel-cmdline.md` | Split `agent-inference.slice` (`MemoryHigh=16.5G`, `MemoryMax=17.5G`) from `user-1000.slice`; make `user-1000.slice` cap driven by measured clean desktop p95 (`MemoryHigh` primary); document exact `ttm.pages_limit=4718592` (18 GiB) / `5242880` (20 GiB). | 0 |
| `common/config.toml`, `common/config.py`, `common/schemas.py` | Update `[brain]` defaults for Inkling 2 Mini (`ctx_size=16384`, `ubatch_size=256`, `runtime`, `max_action_tokens=60`); fix stale `[npu]` tags (`lfm2.5-it:1.2b`, `embed-gemma:300m`); add `[mod]` on-demand process config and GUI action/audit schemas. | 0, 2 |
| `brain/llama-server.service`, `brain/flm-serve.service` *(new)*, `brain/install-unit.sh`, `brain/render_unit.py` | Install into `/etc/systemd/system/` (`agent-inference.slice`), add mutual `Conflicts=`, remove `--mlock` & `OOMScoreAdjust=-900`, add `OOMScoreAdjust=+300`, enforce `-ub 256`/`-ub 128` pre-flight memory guard, and apply §3.3D zero-egress sandbox to `flm-serve.service` and `flm-embed.service`. | 0 |
| `bench/run_llama_bench.sh`, `bench/run_screenshot_bench.py` *(new)*, `bench/parse.py`, `bench/report.py` | Make `--engine` select real binaries (`vulkan` / `rocm` / `flm`), parse startup logs to prove active backend & layer offload, add 20-screenshot multimodal runner capturing per-stage ViT/prefill/decode ms, package energy (J), PSS, GTT, swap, major faults/s, temps, and `journalctl -k` resets/TDRs; add Decision Gates `G1`–`G7` reporting. | 0, 1 |
| `parity/` *(new package: `golden.py`, `run_parity.py`, `tests/`)* | Offline `UD-Q8_K_XL` golden generator on 50 synthetic screenshots, click-target bounding-box agreement scorer (`≥ 98%`), `brain/toolcall_harness.py` 60-run wrapper, and embedding deviation regression canary (`≤ 1.25×` baseline). | 2 |
| `gui/` *(new package: `capture.py`, `input.py`, `schema.py`, `policy.py`, `loop.py`, `tests/`)* | Screenshot capture with `frame_sha256` + monotonic `step_id`, 1080p (and fallback 720p+ROI) framing, strict `≤ 60`-token action JSON schema, destructive-action confirmation & allowlist policy, pre-click re-capture drift guard, kill switch, and ≥ 20-screen prompt-injection red-team suite. | 2 |
| `gate/mod.py`, `gate/mod_launcher.py` *(new)*, `hands/tests/test_enospc.py` *(new)* | Keep `gate/pipeline.py` fail-closed contract intact; add on-demand short-lived launcher (FLM sandboxed `lfm2.5-it:1.2b` when `llama.cpp` is brain; CPU `llama-server` when FLM is brain); add `ENOSPC` fail-closed unit test on `AuditLog.write()` + `gate.pipeline.run()`. | 3 |
| `eval/cases_screen.json` *(new)*, `eval/run_eval.py` | Add ≥ 36 synthetic OCR/screenshot/paraphrase/prompt-injection/canary cases (total ≥ 100) and real-mode 3-way comparison harness (separate on-demand reviewer vs isolated slot vs pass-through stub). | 3 |
| `npu_vit/` *(conditional Phase 4 only — do NOT create unless `G7` passes)* | Thin wrapper around MIT `flm-dev-kit/FLM_Xclbin` Qwen3-VL-4B vision kernels + `mtmd_helper_decode_image_chunk` client bridge + `(frame_sha256, step_id)` guard + checked `AMDXDNA_SYNC_BO` + lazy GPU `mmproj` fallback + fault-injection tests. | 4 (cond.) |

---

## 7. Formal Closure of Option 3, Dissent & Re-Entry Conditions

### 7.1 Formal Closure of Bespoke Option 3 (Unanimous 6/6)
Bespoke Option 3 (local custom AIE2P `MUL_MAT_ID` / DMA-BUF LLM prefill kernels) is **formally closed** in this plan. Zero engineering days are allocated to Option D's spike.

**External Upstream Re-Entry Criteria (ALL must hold before ever reopening):**
1. An **upstream-merged mainline `ggml-xdna` backend** (`ggml-org/llama.cpp#21725` or equivalent maintained backend) runs natively on Linux `amdxdna` (`Krackan Point`).
2. **Zero duplicated LLM weight bytes** in RAM (in-place 4-bit GGUF consumption fitting inside `agent-inference.slice`).
3. Measured **≥ 2.0× end-to-end prefill speedup** over the best stock GPU configuration (Vulkan/ROCm 10.x) on Inkling 2 Mini (or successor target model) at 25 W on this laptop.
4. Passes layer-wise + 50-screenshot task parity (`G3`) **and** a **≥ 72-hour soak** with 0 `amdgpu` ring timeouts/resets and 0 `amdxdna` TDRs.

### 7.2 Carrying the Option C Dissent (`pragmatist-critic`) as an Automatic Exit Ramp
`pragmatist-critic` (1/6 seats, 1/7 weight) argued for **Option C** (pure off-the-shelf `llama.cpp` delivery, zero custom NPU kernel tracks including Option 2, and sequencing FLM strictly *after* Option 1 misses latency rather than Day-1 dual-tracking). This plan preserves Option C as a **built-in automatic exit ramp** with zero wasted work:
- If **Lane 1 (`llama.cpp` Vulkan/ROCm 10.x)** passes `G3`–`G5` outright (`p50 ≤ 8.0 s`, `p95 ≤ 12.0 s`, `≥ 10 tok/s`, `≤ 88 °C`), **Phase 4 (Option 2) closes automatically at 0 engineering days**.
- If **Lane 2 (`FLM v1.0.14`)** fails the 15-minute Day-1 SDK check (`G1B`) or hits `#709` `err=-12` on the first run, Lane 2 terminates cleanly inside 1 day without delaying Phase 2 GUI delivery.
- Zero developer hours are permitted on `mlir-aie`, Peano, `flm-dev-kit` compilation, or `amdxdna` code until **after** Phase 1–2 stock baselines and the live GUI agent exist.

---

## 8. Risk Register & Verification Traceability

| ID | Risk | Severity | Early Warning / Detection | Mitigation & Owner |
|---|---|---|---|---|
| **R1** | `ENOSPC` disk exhaustion during model pulls or silent audit-log truncation (`V26`, `V27`, `V81`) | High | `df -h /` < 45 GiB; `ENOSPC` unit test | Free ≥ 45 GiB (seq) / ≥ 75 GiB (conc) in Phase 0; enforce sequential download→test→delete; verify `AuditLog` fails closed on `ENOSPC`. |
| **R2** | `FastFlow-SDK` v0.1.0 (2026-11-23) predating PR `#1131` (2026-11-25) (`V80`) | Medium | `flm list` check in first 15 min of Lane 2 | Strict 2–3 day time box on Lane 2; if missing and not cleanly buildable, mark `"not installable"` and run Lane 1. |
| **R3** | Root `mmproj-F16.gguf` fails to load on mainline `llama.cpp ≥ b12611` (`V70`) | High | Day-1 `llama-mtmd-cli` smoke test (`G1A`) | Run `G1A` before larger downloads; Lane 2 (`Inkling-2-Mini-NPU2` ships its own ViT) provides immediate vision fallback. |
| **R4** | `ROCm/FastFlowLM#709` `MAP_LOCKED` `err=-12` OOM or browser freeze (`V64`) | High | `flm serve` startup log + `MemAvailable < 2.0 GiB` | Run inside `agent-inference.slice` (`MemoryMax=17.5G`, `OOMScoreAdjust=+300`) at `-c 16384` first, never co-resident with `llama-server`; log `err=-12` as clean fail. |
| **R5** | Unfused relative-position bias OOM (`+3.00 GiB` @ `-ub 512`) or `user-1000.slice` 5 GiB clash (`V15`, `V29`, `V47`, `V78`) | High | Pre-flight memory logger + `setup/verify.sh` | Hard-require `16K/-ub 256` or `32K/-ub 128` (`0.75 GiB` bias); split `agent-inference.slice`, drop `--mlock`, flip `OOMScoreAdjust=+300`. |
| **R6** | Silent misclicks from 3-bit quant or NPU `bfp16` ViT drift (`rel-L2` 0.11–0.15) (`V23`, `V61`, `V81`) | Critical | `parity/run_parity.py` `< 98%` click match | Mandatory 50-screenshot offline parity vs `UD-Q8_K_XL` + 60-run tool-call check on every quant/runtime/update; embedding regression canary at `1.25×`. |
| **R7** | On-screen prompt injection triggering destructive GUI clicks or secret exfiltration (`V51`, `V55`) | Critical | `gui/tests/test_injection_redteam.py` | Mandatory `gui/policy.py` allowlist + destructive-action human confirmation + data/instruction separation + ≥ 20-screen injection red-team before autonomous loops. |
| **R8** | Closed FLM binary telemetry/egress (brain, reviewer, or existing `embed-gemma`) (`V56`, `V59`) | Critical | `IPAccounting=yes` > 0 or `connect()` succeeds | Synthetic-only data in Phase 1; verified egress=0 sandbox on **all** FLM units; SHA-256 pinning + MIT `flm-dev-kit/` source rebuild gate (`G6B`) before permanent production use. |
| **R9** | Concurrent `amdxdna` column contention (FLM brain + FLM reviewer) or Option 2 stale embeddings | High | `journalctl -k` TDRs; frame hash mismatch | Use CPU `llama-server` for on-demand reviewer whenever FLM is the brain; stamp Option 2 embeddings with `(frame_sha256, step_id)` and test fault-injection fallback. |
| **R10** | Inkling +38% token verbosity pushing 10 tok/s decode past `8.0 s p50` (`V12`, `ADDENDUM-01A` item 13) | Medium | `bench/run_screenshot_bench.py` `action_tokens` | Enforce `max_tokens <= 60` via strict action JSON schema; if 1080p still exceeds 8 s p50, trigger Playbook F1 (720p + ROI crop). |
