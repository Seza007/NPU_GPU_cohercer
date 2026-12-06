# Memory diet (Rust question) and Qwen4 35B mode — plan r1

Status: design, round 1 (2026-12-06). Gemini Neon critiques this draft next. Nothing here is implemented or committed.

Branch: `dev/v2-parallel` at `cc77c06`, with the uncommitted Inkling filename edits in `scripts/cohercer.py:65` and `bench/inkling/harness/*`.

Hardware: Krackan 1 APU. 22.75 GiB LPDDR5X shared by RAM, GTT and NPU BOs. GPU cap is 512 MiB VRAM + 11.38 GiB GTT. Swap is zram 11.4 GiB plus an 8 GiB swapfile [M: `swapon --show`].

Provenance labels are the same as r2 (`v2_parallel_cohercer_plan_r2.md`):

- **[M]** measured, with the command named.
- **[H]** read from source or a GGUF header, with file:line.
- **[E]** estimate, with the formula.
- **[U]** unverified. A WP must settle it before anyone relies on it.

---

## 0. Answers up front

1. **Rust buys almost no memory.**
   - The Python CLI peaks at **32–36 MiB RSS** [M: `getrusage(RUSAGE_CHILDREN)` around `cohercer.py preflight --help` and `cohercer.py status`]. That is 0.15% of the 22.75 GiB pool.
   - It is resident only in foreground `serve`, where it sits in `Popen().wait()` [H: `scripts/cohercer.py:3090-3101`]. In daemon mode the parent exits after `Popen(start_new_session=True)` [H: `:3031-3086`], so the steady-state cost is 0.
   - Weights, KV, and pinned BOs are 10–20 GiB. They live in llama.cpp and ggml-xdna (C++).
   - Rust can only run out of process here. In-process Rust would need either a llama.cpp change, which r2 forbids, or a rewrite of the ggml backend `.so`, which saves no bytes.
2. **The real memory wins are C++ and config fixes, not Rust.** The largest is **F1**:
   - ggml-xdna in ACCEL mode claims `MUL_MAT_ID`. That turns MoE expert weights, which would otherwise be file-backed, evictable mmap pages, into **pinned anonymous RAM**.
   - It does so while making **0 NPU dispatches**.
   - This is the most likely cause of the Inkling global OOM, and it would sink any Qwen4 MoE run.
3. **"Qwen4 35B" is `Qwen4-35B-A3B`**, released 2026-12-04, Apache-2.0.
   - It is a hybrid MoE: 40 blocks, 256 routed experts with 8 used, 1 shared, and about 3 B active parameters.
   - It also carries a **10.7 GiB per-layer n-gram embedding table (PLE)**. llama.cpp reads that table lazily from disk.
   - The local `~/llama.cpp-inkling` tree already has the `qwen4exp` architecture. The header keys and tensor names of a real GGUF match its loader [H, §4.3].
4. **No Qwen4 quant fits fully in RAM.** It can run when three conditions hold:
   - the PLE stays lazy and file-backed;
   - XDNA is off;
   - the non-PLE weights (13.0 GiB for IQ2_M [H: header]) are split between GTT and file-backed CPU experts with `--n-cpu-moe`.
   Recommended quant: **IQ2_M** (bartowski, 25.5 GB file). The stretch option is IQ3_XXS (15.25 GiB non-PLE [E]). **Q4_K_M (21.6 GiB non-PLE) does not fit.**
5. **The NPU gives Qwen4 about 0.** The bulk of the FLOPs is `MUL_MAT_ID`, which has no T1 route.
   - At `-ngl 99` there are no host-layer dense matmuls.
   - Most dense tensors in common quants are `q8_0`, which XDNA rejects.
   - The Qwen4 mode therefore ships with XDNA **off**. §4.6 gives the math.

---

## 1. Where memory actually goes

### 1.1 Pools

The machine has one physical pool. Four kinds of bytes compete for it:

| Pool | Evictable? | Who allocates | Visible as |
|---|---|---|---|
| File-backed mmap (CPU weights with mmap, lazy PLE rows) | Yes. Clean page cache is dropped under pressure and re-read from disk. | llama.cpp loader [H: `llama.cpp/src/llama-model-loader.cpp:1551-1566`] | `Cached`, part of `MemAvailable` |
| Anonymous RAM (KV on CPU, compute buffers, `XDNA_Host` weights) | Only to swap/zram | llama.cpp, ggml-xdna | `AnonPages` |
| Pinned anonymous memory (XDNA userptr BOs, XRT `host_only` BOs) | **No** | ggml-xdna [H: `src/xdna-buffer.cpp:313-330`, `src/xdna-exec.cpp:720-840`] | `Unevictable`/`Mlocked` [H: `scripts/run_soak_test.py:10,21`] |
| GTT (Vulkan buffers, Vulkan_Host) | No (TTM) | ggml-vulkan | `mem_info_gtt_used`. Not charged to memcg [U] |

r2's budget rule (`v2_budget.fits`) charges every byte to RAM, and GTT bytes to the GTT cap as well. That rule stays. This plan adds the **evictability** axis. An evictable byte can stand in for a pinned one only when the evictable byte is cold.

### 1.2 Estimated split per mode (to be replaced by WP-M3 measurements)

| Component | 27B Mode 2a, `ngl 36`, ctx 16k | Inkling v3.1 Q4_K_M, XDNA on | Qwen4 IQ2_M, XDNA off (proposed) |
|---|---|---|---|
| Vulkan weights (GTT) | ≈ 36/65 · 15.65 ≈ 8.7 GiB [E] | experts not CPU-moe'd [E] | ≈ 9.0 GiB (dense 1.36 + output 0.51 + about 70% of experts) [E] |
| Host-layer weights | ≈ 29 blocks · 0.2155 ≈ 6.25 GiB, **pinned anon** in `XDNA_Host` [E: r2 §4] | supported-type experts **pinned anon** (F1) | ≈ 3.2 GiB experts, **file-backed** CPU mmap [E] |
| Token embedding | CPU mmap, file-backed | CPU mmap | 0.50 GiB, CPU mmap [H] |
| PLE table | — | — | 10.73 GiB on disk, lazy. Resident is the touched-row working set [U] |
| KV + recurrent state | ≈ 1.65 GiB incl. compute [E: r2 §4] | q8_0 ctx 32k | ≈ 0.33 GiB KV + 0.06 GiB GDN state + about 0.1 GiB indexer at 32k [E, §4.4] |
| Compute buffers | in the above | | ≈ 0.6–1.0 GiB [E] |
| XDNA staging BOs (pinned) | ≈ 0.1–0.2 GiB, grow-only (F4) [E] | same | 0 (XDNA off) |
| ggml-xdna `.so` + XRT runtime | tens of MiB [U] | same; r2 WP-34 measures it | 0 |
| Python CLI | 32–36 MiB foreground, 0 daemon [M] | same | same |

Each row shows its order of magnitude. Weights dominate every mode by about 300×. A Rust CLI touches only the last row.

### 1.3 Findings

**F1: ACCEL mode turns MoE experts into pinned anon RAM, with 0 dispatches.** [H]

- ACCEL `supports_op` accepts `GGML_OP_MUL_MAT_ID` whenever the weight dtype is supported and the batch is at least `min_batch` [H: `src/ggml-xdna.cpp:1283-1313`].
- The XDNA buffer type is the device's default buft [H: `:1089-1092`]. Its `get_host_buffer_type` returns `nullptr` [H: `:1094-1097`], and `caps.buffer_from_host_ptr = false`, `mmap_support = false` [H: `:993-999`].
- So the loader's "use CPU buffer under mmap" override never fires for it [H: `llama.cpp/src/llama-model-loader.cpp:1212-1220`]. Weights selected into `XDNA_Host` get `ggml_backend_tensor_set` copies [H: `:1565`] into an anonymous `MAP_PRIVATE` + `MADV_HUGEPAGE` region, which is then imported as an `xrt::ext::bo` userptr [H: `src/xdna-buffer.cpp:317-335`]. That pins the pages.
- The T1 path has no `MUL_MAT_ID` route. A T2 path exists only behind the opt-in `GGML_XDNA_ALLOW_T2` [H: `src/ggml-xdna.cpp:246`, `src/xdna-exec.cpp:2112`; `tests/test_api_v3_hardening.cpp:515`]. With the default config the result is 0 NPU dispatches [M: `bench/inkling/TUNING.md:37,150`; r2 §6].
- The cohercer preflight already models this placement. It says ggml-xdna "moves supported experts to XDNA_Host (RAM)" [H: `scripts/cohercer.py:1688-1691`]. It treats that as neutral for the total, but it is not: those bytes stop being evictable.
- **Fix:** C++ only (WP-M1). Rust adds nothing here.

**F2: dense Mode 2a host layers also live in pinned anon memory, by design.** [H]

- The T1 path reads weights zero-copy through a sub-BO of the userptr BO [H: `src/xdna-exec.cpp:1934-1949`, `:2244-2250`]. Pinning is the price of zero-copy.
- In steady state this costs about the same bytes as file-backed mmap, because the weights are hot either way. Load-time peak is page cache plus anon, but the page cache half is reclaimable.
- **Conclusion:** a no-copy path (`buffer_from_host_ptr` over the file mapping) would change evictability, not size. It is a probe at most (WP-M6, deferred), not a win to count on.

**F3: the preflight misplaces Qwen4's PLE and ignores lazy tensors.** [H]

- `place_moe_tensors` treats only names starting with `token_embd` as input-layer tensors [H: `scripts/cohercer.py:1470-1471`].
- `per_layer_token_embd.weight` (10.73 GiB, iq4_nl) matches no `blk.N.` prefix. At `ngl 99` it falls to `cpu_list = n_slots < first_gpu`, which is false, so it is charged to **`vulkan0`** [H: `:1472-1483`].
- llama.cpp actually places it on the CPU as a `LAYER_INPUT` `GET_ROWS` tensor [H: `llama.cpp-inkling/src/llama-arch.cpp:1227`]. Under the default `--lazy-mode auto` (lazy for arch-marked tensors over 4 GiB, mmap only) it is read on demand [H: `llama.cpp-inkling/include/llama.h:221-223`, `common/common.h:514`, `src/models/qwen4exp.cpp:216-217`].
- **Effect:** today's preflight would report a GTT shortfall of more than 10 GiB for every `--n-cpu-moe` value and refuse a configuration that fits.
- **Second gap, CPU_REPACK:** the preflight treats every CPU weight as file-backed under mmap (`file_backed = placed["cpu"] if mmap`) [H: `scripts/cohercer.py:1640`].
  - The CPU backend's extra buffer type repacks matmul weights of types Q4_0, Q4_K, Q2_K, Q5_K, Q6_K, IQ4_NL, MXFP4, Q8_0 and Q1_0 into anonymous memory [H: `llama.cpp-inkling/ggml/src/ggml-cpu/repack.cpp:4979-5150`].
  - So CPU-moe'd experts of those types are anon (swappable, not pinned), not file-backed.
  - `-nr`/`--no-repack` turns repacking off [H: `llama.cpp-inkling/common/arg.cpp:2406-2408`].
  - For Qwen4 this matters for Q2_K (q2_k/q4_k experts), not for IQ2_M (iq2_s/iq3_s/iq4_xs experts, none repackable) [H: layout histograms].
- **Third gap, `--fit`:** llama-server's own fit pass defaults to **on** and adjusts unset model and context arguments to free device memory [H: `llama.cpp-inkling/common/common.h:504`, `common/arg.cpp:2864-2873`]. cohercer must pass `-fit off` so its preflight is the one source of placement.

**F4: XDNA staging BOs are grow-only and unreported.** [H]

- `XdnaStageRing::ensure`, `XdnaAStageSlot::ensure` and `batch_slots.resize(n_runs)` only grow [H: `src/xdna-exec.cpp:734-740`, `:786-835`, `:2952`]. The BOs are `host_only`, so they are pinned.
- Size [E]: for the 27B FFN (K=5120, N=17408, M=512) one run's C buffer is 512·17408·4 = 34 MiB and its A buffer is 512·5120·2 = 5 MiB. A 2–4-run wave gives about 80–160 MiB.
- This is small, but it is unaccounted and never shrinks. The fix is C++ (report first, then trim if the report justifies it): WP-M2.

**F5: the hybrid KV model overcharges Qwen-family hybrids.** [H]

- `compute_kv_cache_bytes` charges KV for every block, with only SWA special-cased [H: `scripts/cohercer.py:1489-1560`]. It does not read `full_attention_interval` or `attention.recurrent_layers`.
- For Qwen4, only 10 of 40 blocks hold KV [H: header `qwen4exp.attention.recurrent_layers`, `full_attention_interval = 4`]. The other 30 hold a fixed GDN state, so the estimate is about 4× too high.
- This is safe (it over-reserves) but steers the user toward needless `--n-cpu-moe`. The Qwen 3.5/3.8 dense modes (`qwen35` arch, also GDN-hybrid) are overcharged the same way [U: confirm on their headers].

**F6: there is no runtime memory guard.**

- `harness_guarded_run.sh` checks `MemAvailable` once, before `exec` [H: `bench/inkling/harness/harness_guarded_run.sh:31-46`]. `mem_collect.py` only samples.
- `cohercer serve` warns and launches anyway on a MoE no-fit [H: README:20; session note 2026-12-02].
- Nothing makes the kernel prefer killing `llama-server` over the desktop.
- **Fix:** config/process work (cgroup scope + `oom_score_adj`), WP-M4. A small Rust watchdog is optional on top (WP-M5).

**F7: disk and SSD constraints for Qwen4.** [M, updated 2026-12-06 after the user attached the SSD]

- `/` (ext4, nvme0n1p7) has **21 GB free** [M: `df -h`]. The recommended IQ2_M file is 25.5 GB and does not fit there.
- The ADATA SC610 is `/dev/sda2`, NTFS, 932 GB with **830 GB free**. It is mounted through udisks with the in-kernel **`ntfs3`** driver at `/run/media/eternal_whisker/ADATA SC610` [M: `udisksctl mount -b /dev/sda2 -t ntfs3`, `findmnt`]. That is the path the `~/models` Qwen symlinks expect, and both now resolve.
- It is attached over **USB at 5000 Mb/s** (USB 3.2 Gen 1), so sequential reads top out at about 400 MB/s [E: link rate]. The kernel reports it as rotational (`queue/rotational = 1`), which is common for USB bridges [M]; random-read latency is [U]. **A copy to this drive on 2026-11-29 ran at about 20 MB/s** [M: session memory note]. If reads are similar, a 25.5 GB download-to-SSD takes about 20 min, and any expert or PLE page miss during decode is very expensive. WP-Q6 must record a cold sequential read rate (`dd` of 1 GiB from the GGUF with `iflag=direct`) before the first load.
- With lazy PLE reads and CPU-moe experts paged from this drive, the USB link sits on the decode path. WP-Q6 measures page-cache hit rate and decode speed. Copying the Qwen4 file to internal NVMe is not possible with 21 GB free on `/`.
- The mount is not persistent: a replug or reboot needs `udisksctl mount -b /dev/sda2 -t ntfs3` again (the default udisks driver choice may be `ntfs-3g`, which is FUSE and slower for mmap).

---

## 2. Rust: what moves, what does not

| Candidate | Memory gain | Other gain | Verdict |
|---|---|---|---|
| Rewrite the `cohercer` CLI as a static binary | −30 MiB foreground, 0 daemon [M] | Starts faster; no Python needed on the target | **No for memory.** Possible later for distribution. Not in this plan. |
| Rewrite preflight/fit math | 0 (runs before the model loads) | none | **No.** The math is pure Python with tests (`tests/py/test_moe_preflight.py`, `test_v2_budget.py`). |
| Rewrite the ggml-xdna backend in Rust behind the C ABI | 0: the same weights, BOs and staging | Memory safety in pointer code | **No.** It is a full rewrite with XRT C++ FFI, and every v2 WP would be redone. |
| Rust memory governor inside llama-server | — | — | **Impossible** without changing llama.cpp (r2 constraint). |
| **Rust watchdog `xdna-memguard`** (out of process) | Prevents the OOM, does not shrink use | `mlockall`'d, about 2–4 MiB [E]; keeps acting under pressure; polls PSI | **Optional (WP-M5)**, after WP-M4. The Rust toolchain is not installed [M: `which cargo rustc` found none], so installing it is a user decision. |

FFI note for WP-M5: the watchdog needs no ggml FFI. It reads `/proc/pressure/memory`, `/proc/meminfo`, `/sys/class/drm/card*/device/mem_info_gtt_used`, and the child's `/proc/<pid>/smaps_rollup`, and it signals the child. Any future Rust code that must touch ggml should go through `ggml-backend.h` C functions from a separate process tool, never by linking into `llama-server`.

---

## 3. Memory-saving fixes (non-Rust), ranked by bytes

| # | Fix | Where | Bytes it saves or makes evictable | WP |
|---|---|---|---|---|
| 1 | Do not claim `MUL_MAT_ID` in ACCEL unless a MoE T1 route exists | C++ `src/ggml-xdna.cpp` | All XDNA-typed CPU-moe'd experts. For Inkling Q4_K_M that is up to the full CPU-moe expert set (multi-GiB) [U: WP-M3]; for Qwen4 Q2_K/Q4_K_M, the q4_k/q6_k expert tensors | M1 |
| 2 | Qwen4 mode with XDNA off, lazy PLE kept, `-nr` | cohercer preset | 10.7 GiB PLE stays file-backed; CPU-moe experts stay file-backed (not repacked into anon) | Q3 |
| 3 | Correct the PLE and lazy placement in preflight | Python | Prevents false no-fit refusals (> 10 GiB phantom GTT) | Q1 |
| 4 | Hybrid KV and state model | Python | About 0.9 GiB phantom KV at Qwen4 32k [E]; less for 27B | Q2 |
| 5 | cgroup scope + `oom_score_adj` for llama-server | Python launcher | Does not save bytes. Turns a desktop OOM into a server OOM, and puts page-cache reclaim inside the scope | M4 |
| 6 | Report staging BO bytes; trim after idle if large | C++ `src/xdna-exec.cpp` | 0.1–0.2 GiB [E] | M2 |
| 7 | Measure and stop loading ggml-xdna where dispatches are 0 | config | the `.so` + XRT runtime (tens of MiB [U]) | M3 measures; r2 WP-34 already owns the decision |
| 8 | No-copy `XDNA_Host` from the file mmap | C++ | Evictability only (F2) | M6 (deferred probe) |

---

## 4. Qwen4 35B

### 4.1 Identity

- **Most likely target: `Qwen/Qwen4-35B-A3B`**, released 2026-12-04, Apache-2.0 [web: huggingface.co/blog/qwen4; unsloth.ai/docs/models/qwen4].
  - The official `config.json` reports `model_type: "qwen4_moe"`, `Qwen4MoeForConditionalGeneration` [M: fetched].
  - "35B" counts the main parameters. The checkpoint holds about 56.4 B parameters including the PLE table [H: bartowski `layout.json` `total_params = 56,376,690,560`].
- **Alternatives, if the user meant something else:** `Qwen3.5-35B-A3B` or `Qwen3.6-35B-A3B`. Both are `qwen35moe` arch, about 20–21 GB at Q4_K_M, and both load on stock `~/llama.cpp` [H: `llama.cpp/src/llama-arch.cpp:42`].
- No dense Qwen4 35B exists [web: no other Qwen4 size found].
- The preset globs must not catch a Qwen3.x 35B file (WP-Q3 test).

### 4.2 Architecture [H: GGUF header of `bartowski/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-IQ2_M.gguf`, first 32 MiB fetched with HTTP Range]

| Key | Value |
|---|---|
| `general.architecture` | `qwen4exp` |
| `block_count` | 41 (40 + 1 MTP/nextn block) |
| `embedding_length` | 2048; hyper-connections `count = 4`, `low_rank = 256` |
| layers | `full_attention_interval = 4`: 30 Gated-DeltaNet and 10 QSA (sparse attention) blocks |
| attention | 16 Q heads, 2 KV heads, `key_length = value_length = 256`; indexer 4 heads × 128, `top_k = 2048`, `compress_ratios = 4` on QSA blocks |
| GDN | `ssm.state_size = 128`, `group_count = 16`, `time_step_rank = 32`, `inner_size = 4096`, `conv_kernel = 4` |
| MoE | 256 experts, 8 used, `expert_feed_forward_length = 512`, shared expert 512. Gate and up are **separate** tensors in this file (`ffn_gate_exps`, `ffn_up_exps`) |
| PLE | `per_layer_token_embd.weight` `[128, 160,003,584]` = 20.48 B params; `ple.layers = [1]`, `ngram_size = 3`, `heads_per_ngram = 8` |
| context | 1,048,576 native |
| vocab | 248,320 (output `[2048, 248320]`) |
| ops | `ggml_lightning_indexer`, `ggml_dsv4_hc_post`, `GGML_OP_DSV4_HC_PRE`, `top_k_mask`. The Vulkan backend has cases for each [H: grep counts in `llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp`]. Whether each is supported at these shapes is [U] |

### 4.3 llama.cpp support

- **`~/llama.cpp-inkling`** (API v3, at `115deee8`, #33217) has `LLM_ARCH_QWEN4EXP` [H: `src/llama-arch.cpp:49`, `src/models/qwen4exp.cpp`].
  - Every `LLM_KV_*` key that `qwen4exp.cpp` reads is present in the header [H: key diff, this session].
  - Every header tensor name maps to a loader tensor, either directly or through the `create_tensor_qkv` and `create_tensor_gate_up_exps` helpers [H: name diff].
- **Stock `~/llama.cpp`** (API v2, Aug 2026) has no `qwen4exp`.
- Upstream added mainline support in llama.cpp #33626 [web: unsloth docs]. bartowski quantized with b12969.
- **Consequence:** the Qwen4 mode uses the inkling tree and `build-v3`. No tree update is needed **unless** WP-Q6's first load fails. Updating the tree breaks r2's "trees are not modified" rule and is a user decision (§9).

### 4.4 Fit math

Budget [E, r2 §4 rules]:

- RAM pool: 22.75 GiB − 3.5 "other" floor − 1.0 free margin = **18.25 GiB** for the model process.
- GTT: 11.38 − 0.5 guard [H: `cohercer.py:1346`] = **10.88 GiB**.

Header-derived byte split (bartowski). IQ2_M is exact from the header [H]. The other quants are [E], from each `layout.json`: `file_bytes_pred` minus PLE at its pinned type. PLE is 20.48 B params at q4_0/iq4_nl (4.5 bpw) or q5_0 (5.5 bpw).

| Quant | File | PLE (lazy, disk) | Non-PLE | Fits 18.25 − KV/compute (≈ 1.2) = 17.0 GiB? |
|---|---|---|---|---|
| IQ2_XS | 23.6 GB | 10.74 GiB q4_0 | 11.22 GiB | yes, slack ≈ 5.8 |
| **IQ2_M** | 25.5 GB | 10.73 GiB iq4_nl | **13.03 GiB** [H] | **yes, slack ≈ 4.0** |
| Q2_K | 26.3 GB | 10.74 GiB q4_0 | 13.77 GiB | yes, slack ≈ 3.2. Its q2_k/q4_k experts are repackable (anon unless `-nr`) and q4_k is XDNA-claimable (F1 if XDNA is on) |
| IQ3_XXS | 27.9 GB | 10.74 GiB iq4_nl | 15.25 GiB | tight, slack ≈ 1.75 |
| Q3_K_M | 29.7 GB | 10.74 GiB q4_0 | 16.93 GiB | no (slack ≈ 0.07, inside the error) |
| IQ4_XS | 32.2 GB | 10.74 GiB iq4_nl | 19.26 GiB | no |
| Q4_K_M | 37.3 GB | 13.13 GiB q5_0 | 21.61 GiB | no |

Composition of IQ2_M [H]:

| Part | GiB |
|---|---|
| experts | 10.63 |
| dense | 1.36 |
| `token_embd` | 0.50 |
| `output` | 0.51 |
| MTP block (non-expert) | 0.03 |
| PLE | 10.73 |

GTT split for IQ2_M at `-ngl 99` [E]:

- **Need:** dense + output + KV + compute ≈ 1.36 + 0.51 + 0.5 + 0.8 ≈ 3.2 GiB. That leaves about 7.7 GiB of GTT for experts out of 10.63 GiB.
- **Experts per block:** about 10.63 / 40 ≈ 0.266 GiB, an upper bound. The 10.63 GiB includes the `blk.40` MTP experts (q4_0 pin in the bartowski layouts), so the true per-block figure is slightly lower.
- **`--n-cpu-moe`:** keeping 2.9 GiB of experts on the CPU takes about **11–12** blocks. Those experts are file-backed CPU mmap, which needs XDNA off (F1).

KV and state at ctx 32k, q8_0 [E]:

- KV: 10 blocks · 2 heads · (256 + 256) · 1.0625 B ≈ 10.9 KiB/token, so 32k → **0.33 GiB** and 128k → 1.33 GiB.
- GDN state: 30 blocks · (32 v-heads · 128 · 128 · 4 B + conv) ≈ 30 · 2.1 MiB ≈ **0.06 GiB** per sequence. The v-head count comes from `time_step_rank = 32` [U].
- Indexer cache: 10 blocks · ctx/4 · 128 · 2 rows · 2 B ≈ **0.03 GiB** [U: storage type and layout from `qwen4exp.cpp:81` `indexer_kpool_row = 2`].

The preset caps ctx at **32768**. A user `-c` above 131072 needs `--force`.

PLE working set [U]:

- Each token gathers `heads_per_ngram · …` rows of 128 values per n-gram head across its PLE layers. That is a few KiB per token, but random across a 10.7 GiB file.
- Resident page cache grows with distinct n-grams seen, up to `MemAvailable`. It is evictable, so it is safe for OOM but sets SSD latency on decode.
- WP-Q6 measures it.

### 4.5 Quant recommendation

- **Primary: bartowski IQ2_M** (25.5 GB). Non-PLE 13.03 GiB [H], about 4 GiB slack, and no expert type that is XDNA-claimable or CPU-repackable [H: histogram: `ffn_gate_exps` iq2_s 39 / iq3_s 1; `ffn_up_exps` iq2_s 29 / iq3_s 10 / iq4_xs 1; `ffn_down_exps` iq2_s 32 / iq3_s 7 / iq4_xs 1]. CPU-moe'd experts therefore stay file-backed even without `-nr`. The `blk.40` MTP block is q4_0 (both claimable and repackable), so it must stay on the GPU (it does at `-ngl 99`).
- **Stretch: IQ3_XXS** (27.9 GB, about 1.75 GiB slack [E]). Try it only after IQ2_M has run once under the guards and WP-M3 has measured the real overhead.
- **Not: Q3_K_M and above.**
- **Alternative source: ggml-org Q2_K** (27.9 GB in 3 shards, sidecar MTP files). It is official but bigger, and its shard and MTP layout differs. Prefer bartowski's single file plus embedded MTP.
- **mmproj:** off by default. Vision costs GTT and is out of scope (§8).
- Disk: see F7. The file must go on the SSD.

### 4.6 What can run on the NPU

| Op | Type in IQ2_M [H] | Shape (N×K) | NPU? |
|---|---|---|---|
| routed experts `MUL_MAT_ID` | iq2_s / iq3_s | 512×2048, 2048×512 | **No.** No T1 MoE route. The types are also not in `XDNA_WEIGHT_TYPES` [H: `cohercer.py:186`] |
| shared expert | q8_0 | 512×2048 | No. Q8_0 is rejected [H: `src/ggml-xdna.cpp:1132`] |
| QSA `attn_q` (+gate) | q4_k / q5_k | 8192×2048 | Only on host layers; none at `-ngl 99` |
| GDN `attn_qkv_gate` | q4_k / q5_k / q6_k | 12288×2048 | Same |
| `ssm_out` | q5_k | 2048×4096 | Same |
| `output` | q8_0 | 248320×2048 | No |

In the Q4_K_M quant, every dense tensor is q8_0 [H: layout histogram], so the NPU-eligible set there is empty by type alone.

Why MoE on the NPU is a non-goal here [E]:

- At pp512, each expert sees on average 512 · 8 / 256 = **16 rows**. That is below `XDNA_DEFAULT_MIN_BATCH = 32` [H: `src/xdna_common.hpp:45`] and far below the T1 M-tile of 256/512.
- Each expert GEMM is 512×2048. Per-dispatch overhead would dominate.
- Decode has M = 1.

**Result:** the Qwen4 mode runs with XDNA off. Dispatch count 0 is the expected, recorded outcome, not a bug.

### 4.7 Preset sketch (implemented in WP-Q3/W1)

```python
"qwen4-35b": {
    "name": "qwen4-35b",
    "preferred_filename": "Qwen4-35B-A3B-IQ2_M.gguf",
    "globs": ("*Qwen4-35B-A3B*.gguf",),   # must not match Qwen3.5/3.6-35B-A3B or mmproj/mtp sidecars
    "profile": None, "xdna": False,        # §4.6
    "llama_tree": "inkling",               # API v3 tree; stock has no qwen4exp (§4.3)
    "ngl": 99, "ctx": 32768, "ctx_force_above": 131072,
    "kv_type": "q8_0", "ubatch": 512, "batch": 2048, "flash_attn": "on",
    "moe": True,                           # --n-cpu-moe chosen by the fixed preflight (Q1+Q2)
    "lazy_mode": "on",                     # explicit -lzm on; requires mmap
    "no_repack": True,                     # -nr: keep CPU-moe experts file-backed (F3)
    "fit": "off",                          # -fit off: cohercer preflight owns -ngl/--n-cpu-moe/-c (F3)
    "requires_mmap": True,                 # refuse --no-mmap / -lm off / --mlock without --force
    "mmproj": False, "spec": None,         # MTP measured in Q7 before it becomes a default
    "threads": "auto", "cpu_affinity": "auto",
    "alias": "qwen4-35b-a3b",
}
```

---

## 5. Work packages

Every WP is owner-agnostic. Each is executed by one builder, and a reviewer from a different agent family checks it (Luna pairs where available). "No model" means the WP passes without loading any GGUF tensor data.

### Group A: run now, in parallel, no model, file-disjoint

| WP | Title | Files (exclusive) | Depends |
|---|---|---|---|
| M1 | Gate the `MUL_MAT_ID` claim | `src/ggml-xdna.cpp`, `src/xdna_common.hpp`, new `tests/test_moe_claim.cpp`, `tests/CMakeLists.txt` | — |
| M2 | Staging BO accounting | `src/xdna-exec.cpp` only | — |
| M3 | Memory census tool | new `scripts/mem_census.py`, new `tests/py/test_mem_census.py`, new `tests/py/fixtures/census/*` | — |
| M4 | Guarded launcher builder | new `scripts/launch_guard.py`, new `tests/py/test_launch_guard.py` | — |
| Q0 | Remote GGUF header fixture | new `scripts/gguf_remote_header.py`, new `tests/py/fixtures/qwen4_35b_a3b_iq2_m.header.json`, new `tests/py/test_gguf_remote_header.py` | — |
| Q1 | Placement model v2 (input layer, PLE, lazy) | new `scripts/moe_place.py`, new `tests/py/test_moe_place.py` | Q0 fixture (or a hand-made one) |
| Q2 | Hybrid KV and state model | new `scripts/hybrid_kv.py`, new `tests/py/test_hybrid_kv.py` | Q0 fixture |

M1 and M2 both build `libggml-xdna.so`. Run their builds one after another, not at the same time (r2 build rule). Their source files are disjoint.

### Group B: one owner, after the user commits or discards the dirty `cohercer.py` and `bench/inkling/harness/*`

| WP | Title | Files | Depends |
|---|---|---|---|
| W1 | Wire Q1, Q2 and M4 into `cohercer.py`; add the `qwen4-35b` preset (Q3); add README lines | `scripts/cohercer.py`, `tests/py/test_cohercer_cli.py`, `tests/py/test_moe_preflight.py`, `README.md` | Q1, Q2, M4; user decision D1 |

Q3 (the preset) is folded into W1 because both edit `PRESETS` in the same file.

### Group C: hardware/model-gated, strictly serial, one run at a time, under the §7 rules

| WP | Title | Depends |
|---|---|---|
| M3b | Census runs: 9B Mode 2a, 27B Mode 2a, Inkling with XDNA on/off (Inkling only if a fitting quant exists) | M3, M1, SSD mounted |
| Q5 | Download IQ2_M to the SSD and verify sha256 | user decisions D2, D3 |
| Q6 | First Qwen4 load: XDNA off, `-c 4096`, census | Q5, W1, M4 |
| Q7 | Qwen4 bench: pp512/tg128 sweep of `--n-cpu-moe`; `draft-mtp` check | Q6 |
| M6 | (deferred) probe: userptr BO over a read-only file mmap | M3b shows evictability matters |
| M5 | (optional) Rust `xdna-memguard` | M4, user decision D4 |

### WP details

**WP-M1: gate the `MUL_MAT_ID` claim in ACCEL mode** (C++, no model)

- **Do:**
  - Add `XdnaConfig::claim_mul_mat_id`, read from `GGML_XDNA_CLAIM_MUL_MAT_ID`. Default **0** (proposal; see D5). The claim stays on when `GGML_XDNA_ALLOW_T2=1`, so the opt-in T2 MoE path keeps working.
  - In ACCEL `supports_op`, return `false` for `GGML_OP_MUL_MAT_ID` when it is 0 (at the op check, `src/ggml-xdna.cpp:1283`). IGPU mode is unchanged.
  - Log one INFO line at init stating the setting.
- **Tests** (`tests/test_moe_claim.cpp`, `no_alloc` ggml context, CPU-fallback build, no XRT):
  - (a) ACCEL + env unset: a Q4_K `MUL_MAT_ID` node with batch 512 is not supported;
  - (b) env=1: the same node gets the v1.0.3 answer;
  - (b2) env unset + `GGML_XDNA_ALLOW_T2=1`: the v1.0.3 answer;
  - toggle the env in-process with `setenv` + `xdna::XdnaConfig::reload_from_env()`, as `tests/test_hax_routing.cpp:109-113` does;
  - before coding, grep existing tests for `supports_op` on `MUL_MAT_ID` under T2 and keep them passing;
  - (c) `MUL_MAT` answers are identical in both settings for the fixtures already in `test_hax_routing.cpp`;
  - (d) VmPeak ≤ 250 MiB.
- **Accept:**
  - all pass in both trees (`build/` API v2, `build-v3/` API v3);
  - the existing CTest suite is unchanged;
  - `nm -D` shows no new exported symbols.

**WP-M2: staging BO accounting** (C++, no model)

- **Do:**
  - Track the current and peak bytes of `ring`, `batch_slots`, `a_pool` and instruction BOs.
  - Emit them in the existing stats JSON (`src/xdna-exec.cpp:258` writer) as `staging_bytes_now` and `staging_bytes_peak`.
  - No behavior change. Trimming is a later WP, opened only if M3b shows a peak above 256 MiB.
- **Accept:**
  - both trees build;
  - in the no-XRT build the fields exist and are 0 (a new assertion in an existing stats test, or a small new test in `tests/` if none reads stats; that new file is owned by M2);
  - VmPeak ≤ 250 MiB.

**WP-M3: memory census tool** (Python, no model)

- **Do:** write `scripts/mem_census.py --pid PID [--interval S] [--out JSON]`. Pure-function parsers plus a thin sampler. Per sample, it records:
  - `/proc/PID/smaps` grouped into: anon, file-backed by path (GGUF vs other), `[heap]`, mappings of `/dev/accel/*` and `/dev/dri/*`, and `Locked`;
  - `/proc/meminfo` `MemAvailable`, `Cached`, `AnonPages`, `Unevictable`, `Mlocked`, `SwapFree`;
  - `mem_info_gtt_used`/`vram_used`;
  - `drm-memory-*` lines from `/proc/PID/fdinfo/*`;
  - `/proc/pressure/memory`.
- **Output:** a JSON with min, max and last values, plus a "pools" summary laid out like the §1.2 table.
- **Tests:** parse captured fixture text (committed under `tests/py/fixtures/census/`, made from a small process such as `python -c` with an anonymous mmap). No live model.
- **Accept:** `pytest tests/py/test_mem_census.py` passes; the tool's own RSS is ≤ 40 MiB [M by test via `resource`].

**WP-M4: guarded launcher builder** (Python, no model)

- **Do:** write a pure function `build_guarded_argv(argv, mem_high_bytes, mem_max_bytes, oom_score_adj=1000, scope_name=…) -> list[str]`. It prefixes `systemd-run --user --scope --quiet -p MemoryHigh=… -p MemoryMax=… -p MemorySwapMax=0` and wraps the child so that it writes `/proc/self/oom_score_adj` before `exec`.
  - Use a tiny `sh -c 'echo 1000 > /proc/self/oom_score_adj && exec "$@"'`, or Python `preexec_fn`, chosen by the builder.
- **Fallback:** when `systemd-run --user` is unavailable, return the argv with only the `oom_score_adj` wrapper, and set a flag the caller prints.
- **Caveat recorded in the module docstring:** memcg counts anon and page cache, not amdgpu GTT/TTM pages [U]. GTT is still checked by preflight and the census.
- **Tests:**
  - argv shape;
  - limits rendered in bytes;
  - fallback path;
  - quoting of arguments with spaces;
  - no I/O at import.
- **Accept:** pytest passes; zero subprocesses are spawned in tests (monkeypatch).

**WP-Q0: remote GGUF header fixture** (Python, network, no model)

- **Do:** write `scripts/gguf_remote_header.py URL --max-bytes 33554432 --out JSON`.
  - It fetches with an HTTP `Range` request into a fresh temp dir.
  - It parses with the same header reader as `cohercer.read_gguf_model_tensors`, imported read-only. Run it with `python3 -I`.
  - It drops `tokenizer.*` arrays and writes `{metadata, tensors}`.
  - If the header exceeds `max-bytes`, it fails with a clear message and never retries with a larger range.
  - It sends no user-identifying headers.
- **Commit:** the IQ2_M fixture (a few hundred KiB). Generation is reproducible; the URL is recorded in the fixture.
- **Accept:**
  - the fixture parses;
  - it has `general.architecture == "qwen4exp"`, 912 tensors, PLE nbytes 11,520,258,048, and summed weights 23.76 GiB;
  - the tests run offline against the fixture.

**WP-Q1: placement model v2** (Python, no model)

- **Do:** write `moe_place.place_tensors(tensors, meta, *, n_cpu_moe, ngl, mmap, no_host, lazy_mode, xdna_types, claim_mul_mat_id)`. It also takes `repack`. It returns bytes per pool: `vulkan0`, `vulkan_host`, `xdna_host_pinned`, `cpu_repack_anon`, `cpu_anon`, `cpu_file`, `lazy_file`.
- **Rules:**
  - input-layer tensors (`token_embd`, `per_layer_token_embd`, `tok_embd_per_layer`, any name with `LAYER_INPUT` semantics, listed explicitly) go to the CPU;
  - a tensor is lazy when `lazy_mode` is `on`, or `auto` with size over 4 GiB, **and** the arch marks it (Qwen4: `per_layer_token_embd`) **and** mmap is on;
  - experts go to `xdna_host_pinned` only when `claim_mul_mat_id` is set and their type is XDNA-claimable;
  - CPU matmul weights of a repackable type (Q4_0, Q4_K, Q2_K, Q5_K, Q6_K, IQ4_NL, MXFP4, Q8_0, Q1_0 [H: `repack.cpp:4979-5150`]) go to `cpu_repack_anon` when `repack` is on; `GET_ROWS` tensors (embeddings, PLE) are never repacked;
  - the MTP block (`blk.{n_layer}`) counts only when MTP loading is on.
- **Tests** (fixture from Q0, plus the existing Inkling fixture in `tests/py/fixtures`):
  - PLE is never in `vulkan0`;
  - with lazy and mmap, PLE is `lazy_file`; with `--no-mmap` it is `cpu_anon`;
  - Inkling with `claim_mul_mat_id=True` reproduces today's `xdna_host` numbers to the byte (old `place_moe_tensors` used as the oracle);
  - with False, those bytes move to `cpu_file`.
- **Accept:** all pass; the old function's outputs are unchanged for non-PLE fixtures.

**WP-Q2: hybrid KV and state model** (Python, no model)

- **Do:** write `hybrid_kv.estimate(meta, ctx, kv_type, parallel, ubatch) -> {kv_bytes, recurrent_bytes, indexer_bytes, attn_layers}`. It reads `attention.recurrent_layers` (or `full_attention_interval`), `head_count_kv`, `key_length` and `value_length`, plus the `ssm.*` and `attention.indexer.*` keys.
  - Before coding, the builder reads the state and indexer cache allocations in `llama.cpp-inkling` (`src/llama-model.cpp:3381-3420`, `src/llama-memory-recurrent.cpp`) and cites file:line for each formula.
- **Tests:**
  - Qwen4 fixture: `attn_layers == 10`, KV at 32k q8_0 within ±2% of 10·2·512·1.0625·32768;
  - the recurrent bytes formula is cited;
  - a dense-arch fixture (no recurrent keys) equals today's `compute_kv_cache_bytes` result.
- **Accept:** pytest passes.

**WP-W1: cohercer integration and `qwen4-35b` preset**

- **Do:**
  - Route the MoE preflight through Q1/Q2.
  - Add the preset (§4.7), toolchain selection to the inkling tree, the `-lzm on`, `-nr` and `-fit off` flags (all MoE modes get `-fit off`), and the refusal of `--no-mmap`, `-lm off` and `--mlock` without `--force`.
  - Set `GGML_XDNA_CLAIM_MUL_MAT_ID=0` explicitly in every MoE mode that loads XDNA, in case D5 keeps the C++ default at 1.
  - Launch `serve` through `launch_guard.build_guarded_argv`, with `MemoryMax` equal to the preflight RAM budget + 1 GiB.
  - **The Inkling and Qwen4 modes refuse a no-fit launch unless `--force`** (r2 WP-22 item).
  - Add one README line per mode.
- **Tests:**
  - `--dry-run` argv for `--preset qwen4-35b` against the Q0 fixture as the model header (monkeypatched header reader): XDNA env absent, `-lzm on`, `-nr`, `-fit off`, `-c 32768`, `--n-cpu-moe` in 10..13, and the `systemd-run` prefix present;
  - glob tests: `Qwen3.6-35B-A3B-Q4_K_M.gguf` and `mtp-Qwen4-35B-A3B-Q4_0.gguf` are not selected;
  - the existing 27B/9B/Inkling dry-run argv is unchanged except for the guard prefix.
- **Accept:** the full `tests/py` suite passes.

**WP-M3b: census measurements** (gated)

- **Do:** for each mode that fits, start the server under the §7 rules, run one pp512 + tg128 request, and run `mem_census.py` throughout.
- **Output:** fill §1.2 with [M] values and record the result in `docs/notes/`. This settles F1's byte size for Inkling and the size of the XDNA runtime (r2 WP-34).
- **Accept:** each run ends with min `MemAvailable` ≥ 1.0 GiB, and the JSON files are committed.

**WP-Q5: download**

- **Before:** the SSD is mounted (D2), free space ≥ file + 2 GB, and the user has chosen a quant (D3).
- **Do:** `hf download bartowski/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-IQ2_M.gguf --local-dir <SSD>/models`; check sha256 against the HF LFS pointer; symlink into `~/models`.
- Downloading does not load the model, but do not run it while a build or another model run is active (I/O plus page-cache churn).

**WP-Q6: first load** (gated)

- **Do:** `cohercer serve --preset qwen4-35b --dry-run`, then a real run with `-c 4096`, XDNA off, under the guard, with census on. Send one short chat and a 512-token prompt.
- **Accept:**
  - the model loads on `build-v3`;
  - the output is coherent;
  - min `MemAvailable` ≥ 1.0 GiB;
  - `Unevictable` delta ≤ 64 MiB;
  - GTT used ≤ 10.88 GiB;
  - the PLE resident size is recorded;
  - the log shows no op falling back to the CPU unexpectedly.
- **If the load fails** on a key or tensor mismatch, stop and raise D6.

**WP-Q7: bench** (gated)

- **Do:**
  - `llama-bench` pp512/tg128 at the preflight `--n-cpu-moe`, and at ±2 and ±4;
  - three repeats each, under the guard;
  - `--spec-type draft-mtp --spec-draft-n-max 2` tg check [web: unsloth];
  - perplexity on 32 fixed wikitext chunks for IQ2_M (and IQ3_XXS if it is downloaded).
- **Accept:** the numbers are recorded with their exact commands. No speed gate. MTP becomes the preset default only if tg ≥ 1.2× and greedy output is identical (the r2 WP-32 rule).

**WP-M5: Rust `xdna-memguard`** (optional)

- **Do:** write a single static binary (`musl`, no deps beyond `libc`/`nix`) in a new top-level `tools/memguard/`.
  - It `mlockall`s itself and polls PSI `some avg10`, `MemAvailable` and GTT every 100 ms.
  - Its triggers are configurable. It sends SIGTERM to the child process group, then SIGKILL after 3 s.
  - It writes a JSONL event log.
- **Tests:** unit tests on the parsers with fixtures; an integration test against a `sleep` child with an injected fake `/proc` root.
- **Accept:**
  - binary ≤ 2 MiB;
  - RSS ≤ 4 MiB [M];
  - `cargo test` passes;
  - no change to llama.cpp or ggml-xdna.

**WP-M6: no-copy probe** (deferred)

- Test whether `xrt::ext::bo` accepts a read-only `MAP_PRIVATE` file mapping on amdxdna. Measure `Unevictable` and whether pages stay page-cache-backed.
- Open this WP only if M3b shows that evictability of dense host weights matters.

---

## 6. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| The local `qwen4exp` (pre-#33626) differs from the final upstream graph | Wrong output despite matching keys | Q6 checks coherence; Q7 perplexity vs published numbers; D6 |
| PLE lazy reads from an NTFS SSD are slow, or ntfs-3g is in use (F7) | Decode limited by SSD random reads | Q6 records it; mount with `ntfs3`; consider an ext4 partition (user) |
| CPU-moe experts (≈ 3 GiB, file-backed) get evicted by page-cache churn from PLE reads | Decode throughput collapses, with no OOM | Q7 sweep; the cgroup `MemoryHigh` keeps reclaim inside the scope; lower `--n-cpu-moe` only if GTT allows |
| amdgpu GTT is not charged to memcg [U] | `MemoryMax` does not bound GTT growth | Preflight GTT check; census; watchdog reads GTT |
| D5 default change alters routing for direct (non-cohercer) users of ggml-xdna on MoE | Ops run on the CPU backend instead of HAX CPU | Same math, and dispatches were 0 anyway [M]; M1 test (c) pins `MUL_MAT` behavior |
| New GDN/QSA/hyper-connection ops are unsupported by Vulkan at these shapes [U] | Silent CPU fallback, slow | Q6 log check; record op placement |
| The header-derived fit for non-IQ2_M quants is [E] (layout prediction minus PLE estimate) | Stretch quant may not fit | Run Q0 on that quant's header before downloading it |
| bartowski's split of the MTP block changes the byte count with `load_mtp` | ±0.5 GiB | Q1 counts `blk.{n_layer}` only when MTP is on |
| Agents running builds while a model loads | Global OOM (2026-12-02 precedent) | §7 rule 3 |

---

## 7. Memory safety rules for anyone running a model

1. **Do not load any GGUF** unless the WP says "gated" and you are the only runner. Header parsing (`parse_gguf_metadata`, `read_gguf_model_tensors`, Q0's range fetch) is not loading.
2. **Before a run:**
   - `cohercer serve --dry-run` must report fit with XDNA off for MoE modes;
   - live `MemAvailable` ≥ budget + 1.0 GiB;
   - GTT used ≤ 0.5 GiB;
   - nothing else is building.
3. **Hold `flock /tmp/inkling-model.lock`** (shared by all model runs, not only Inkling) for the full run. Builds wait on the same lock.
4. **Launch through the guard** (WP-M4): a systemd scope with `MemoryMax`, `oom_score_adj = 1000`, and the census running. Until W1 lands, use `systemd-run --user --scope -p MemoryMax=<budget>G -p MemorySwapMax=0 sh -c 'echo 1000 > /proc/self/oom_score_adj && exec llama-server …'` by hand.
5. **Stop the run** if `MemAvailable` < 1.0 GiB or GTT > 10.88 GiB at any sample. Record it as a failure, not a retry.
6. **Never pass these** to a MoE or Qwen4 run: `--no-mmap`, `-lm off`, `--mlock`, or `GGML_XDNA_CLAIM_MUL_MAT_ID=1`. Always pass `-fit off` so llama-server does not silently change the placement that preflight checked.
7. **Never serve these:** Inkling Unbound v3.1 Q4_K_M (OOM, existing memory note); Qwen4 Q3_K_M or larger.
8. **Never write to or format the ADATA SSD** other than adding model files. It holds personal backups.
9. **One model process at a time.** Run `cohercer stop` and confirm GTT is back at baseline ± 64 MiB before the next run.

---

## 8. Non-goals

- Rewriting the cohercer CLI, preflight or ggml-xdna in Rust (§2).
- Any change to `~/llama.cpp` or `~/llama.cpp-inkling` source. A tree **update** to a newer upstream commit is a user decision (D6), not a code change by this plan.
- A T1 `MUL_MAT_ID`/MoE NPU route. §4.6 shows that 16 rows per expert at pp512 cannot amortize a dispatch.
- NPU co-execution (r2 WP-21) for Qwen4 or Inkling.
- Qwen4 vision (mmproj), video, and 1M context.
- Expert streaming or prefetch inside llama.cpp beyond what mmap and `--n-cpu-moe` already do.
- Trimming staging BOs before M2/M3b show it matters.

---

## 9. Decisions needed from the user

- **D1:** commit or discard the dirty `cohercer.py`/`bench/inkling/harness/*` (Inkling Unbound filename). This blocks W1.
- **D2:** done 2026-12-06. The SSD is mounted with `ntfs3` (F7). Still open: whether to add a persistent mount rule so it never comes back as `ntfs-3g`.
- **D3:** quant: IQ2_M (recommended) or IQ3_XXS (stretch).
- **D4:** install a Rust toolchain for the optional WP-M5, or skip it.
- **D5:** the C++ default for `GGML_XDNA_CLAIM_MUL_MAT_ID`: 0 (recommended, memory-safe) or 1 (bit-for-bit v1.0.3, with cohercer setting 0).
- **D6:** if Q6 fails to load or gives incoherent output, either update `~/llama.cpp-inkling` past #33626 (which requires a `build-v3` rebuild and the full API v3 test rerun) or drop the mode.

## Sources

- Web: [HF blog: Qwen 4](https://huggingface.co/blog/qwen4), [Unsloth Qwen4 guide](https://unsloth.ai/docs/models/qwen4), [bartowski/Qwen4-35B-A3B-GGUF](https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF) (including `layouts/*.layout.json`), [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Qwen/Qwen4-35B-A3B config.json](https://huggingface.co/Qwen/Qwen4-35B-A3B), [modelfit Qwen3.5-35B-A3B quant compare](https://modelfit.io/quant-compare/qwen3.5-35b-a3b/) (alternative identity).
- Header: first 32 MiB of `Qwen4-35B-A3B-IQ2_M.gguf`, fetched with HTTP Range, parsed with `cohercer.read_gguf_model_tensors` under `python3 -I`. Not committed. WP-Q0 reproduces it.
