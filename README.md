# NPU_GPU_cohercer Workspace

This workspace hosts three segregated generations of AMD Ryzen AI 7 350 ("Krackan 1" — Radeon 860M RDNA 3.5 iGPU + XDNA 2 AIE2P NPU) heterogeneous inference & agent architectures:

## Workspace Structure

| Generation | Directory / Entrypoint | Summary |
|---|---|---|
| **Plan 1 — Local Admin Agent (v1.0.0)** | [`plans/01_local_admin_agent/`](./plans/01_local_admin_agent/) | Original 7-phase local admin agent stack (`Local Admin Agent — Build Plan.md`, `CONTRACTS.md`, 9 Python packages, privacy scrub gate, RAG memory, contrastive control vectors). Run `bash plans/01_local_admin_agent/run_tests.sh`. |
| **Plan 2 — Hybrid GUI + Runtime** | [`plans/02_hybrid_gui_council/`](./plans/02_hybrid_gui_council/) | Hybrid GUI & dual-accelerator runtime (`plan.md`, `gui/`, `parity/`, hybrid thermal/OOM/gate extensions, 764 unit + e2e tests). Run `bash plans/02_hybrid_gui_council/run_tests.sh`. |
| **Plan 3 — `ggml-xdna` Dynamic Backend (Active)** | [`ggml-xdna/`](./ggml-xdna/) | Zero-fork ABI v2 dynamic `llama.cpp` backend (`libggml-xdna.so`) targeting `/dev/accel/accel0` (`amdxdna` + XRT `2.21.75` + MLIR-AIE/IRON + Peano AIE2P kernels) with native GGUF `XDNA_Host` buffers, Mode 2a `ACCEL` prefill, Mode 1/3 `IGPU` + HAX execution, and TDR CPU fault failover. |

## Running All Tests

```bash
bash run_tests.sh
```
