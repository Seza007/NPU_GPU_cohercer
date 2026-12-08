# WP-O8 (K-N1): Internal NVMe Read-Only Speed Probe (2026-12-08)

- **Branch:** `dev/v2-parallel`
- **Plan ref:** [offload_engines_plan_r1.md](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/offload_engines_plan_r1.md) (§1, §3.1, §3.2, §5 K-N1, §6 WP-O8, §7 D-O3)
- **Device:** `/dev/nvme0n1` (`Micron MTFDKCD1T0QGN-1BN1AABLA`, 953.9G, PCIe link `16.0 GT/s PCIe` × `4`)
- **Filesystem / Mount:** `/dev/nvme0n1p7` (`ext4`, `rw,relatime`) mounted on `/`
- **`df -h /`:** Size `195G`, Used `170G`, Avail `16G`, Use% `92%`
- **Target file (read-only, no model load):** `/home/eternal_whisker/models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf` (regular file, `17,782,517,280` B ≈ 16.56 GiB / 17.78 GB)
- **Memory safety:** `MemAvailable` was `18 GiB` before the probe and `18,379,164 kB` (~17.53 GiB) immediately after (`>= 4 GiB` floor respected throughout).

---

## 1. Sequential `O_DIRECT` Read (`dd`)

Command pattern (`1,073,741,824` B = 1.0 GiB = 1.074 GB per run):
```bash
dd if=~/models/Inkling-2-Mini-Unbound-v3.1-Q4_K_M.gguf of=/dev/null bs=1M count=1024 skip=<offset> iflag=direct
```

| Offset (`skip=`, MiB) | Elapsed (s) | `dd` reported | Exact MB/s (10^6 B/s) | Exact GiB/s |
|---|---:|---|---:|---:|
| `0` | 0.580544 | `1.8 GB/s` | 1,849.54 | 1.72 |
| `4096` (4 GiB) | 0.571845 | `1.9 GB/s` | 1,877.68 | 1.75 |
| `8192` (8 GiB) | 0.577032 | `1.9 GB/s` | 1,860.80 | 1.73 |
| **Mean (3 runs)** | **0.576474** | **1.86 GB/s** | **1,862.67** | **1.73** |

---

## 2. 4K Random Read (`os.pread` + `POSIX_FADV_DONTNEED`, 20 s per QD)

Method (matching Q6 §2; script run under `python3 -I` from `/tmp/claude-1000/nvme_4k_probe.py`, removed after run):
- Opened `O_RDONLY`, set `POSIX_FADV_RANDOM`, evicted page cache with `POSIX_FADV_DONTNEED` before and after each QD run.
- Issued 4,096-byte `os.pread` calls across non-repeating 4 KiB-aligned offsets spanning the full `17,782,517,280`-byte file (`4,341,434` pages) for `20.000 s` at `QD=1` (1 thread) and `QD=16` (16 threads).

| Queue Depth | Ops (20.000 s) | IOPS | MB/s (10^6 B/s) | MiB/s | Mean (ms) | p50 (ms) | p99 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `QD=1` | 183,322 | 9,166.1 | 37.54 | 35.80 | 0.109 | 0.110 | 0.147 |
| `QD=16` | 1,979,405 | 98,968.6 | 405.38 | 386.60 | 0.161 | 0.159 | 0.387 |

---

## 3. Comparison vs ADATA USB SSD (`ntfs3`, `uas`)

Baseline USB SSD numbers from [2026-12-06-qwen4-q6-q7.md](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/notes/2026-12-06-qwen4-q6-q7.md) (§2) and [offload_engines_plan_r1.md](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/offload_engines_plan_r1.md) (§1):

| Metric | ADATA USB SSD (`ntfs3`) | Internal NVMe (`ext4`, `/`) | NVMe / USB ratio |
|---|---:|---:|---:|
| Seq `O_DIRECT` | 400 MB/s | **1,863 MB/s** (`1.86 GB/s`) | **4.66×** |
| 4K `QD=1` IOPS | 5,043.0 | **9,166.1** | **1.82×** |
| 4K `QD=1` p50 / p99 | 0.195 ms / 0.217 ms | **0.110 ms / 0.147 ms** | 1.77× / 1.48× lower lat |
| 4K `QD=16` IOPS | 33,893.9 | **98,968.6** (`405.38 MB/s`) | **2.92×** |
| 4K `QD=16` p50 / p99 | 0.367 ms / 0.884 ms | **0.159 ms / 0.387 ms** | 2.31× / 2.28× lower lat |

---

## 4. Verdict (K-N1 / WP-O8)

- **Internal NVMe sequential `O_DIRECT` read speed:** **1.86 GB/s** (`1,863 MB/s`, `1.73 GiB/s`, range `1.85–1.88 GB/s` across 3 offsets).
- **Is T8 re-check needed?** **NO.** K-N1's pre-registered rule ([offload_engines_plan_r1.md:319](file:///home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/offload_engines_plan_r1.md#L319)) gates re-checking T8 (expert streaming from SSD past RAM) on `seq >= 3 GB/s`. At **1.86 GB/s < 3.0 GB/s**, **T8 remains DEAD** and is not re-checked:
  - One Qwen4 `iq2_s` routed expert (`0.96 MiB ≈ 1.007 MB`) still costs `~0.54 ms` sequential (`~2.5 ms` at QD16 4K random `405 MB/s`) [E], exceeding the `~0.48 ms` per-layer CPU-expert budget even on a single miss per layer.
  - 27b overflow streaming (`2.15 GB ÷ 1.86 GB/s ≈ +1.16 s/token`) [E] still collapses decode below `1 t/s` vs `3.53 t/s` in RAM.
- **T19 / D-O3 impact:** Moving Qwen4 IQ2_M (`25.52 GB`) to `/` cuts raw sequential read time by **~4.7×** (`~64 s` on USB → `~13.7 s` raw at `1.86 GB/s` [E], slower than the `≤ 10 s` plan estimate that assumed `3–5 GB/s`), and cuts cold-start / PLE-miss 4K latency by `~2.3×` (`p50`) / `~2.9×` (`QD=16` IOPS), with **0 steady-state `tg` gain** (K-P1). Proceeding with T19 remains gated on user decision **D-O3** to free `≥ 30 GB` on `/` (`16G` available, `92%` used).
