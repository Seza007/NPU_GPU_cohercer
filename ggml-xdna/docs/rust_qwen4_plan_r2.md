# Memory diet (Rust question) and Qwen4 35B mode — plan r2

Status: design, round 3 of the Opus ↔ Gemini Neon loop (2026-12-06). It supersedes `rust_qwen4_plan_r1.md` and answers `rust_qwen4_plan_r1_neon_review.md`. Nothing here is implemented or committed. This file stands alone; r1 is needed only for history.

Branch: `dev/v2-parallel` at `cc77c06`. The working tree is dirty: `scripts/cohercer.py`, `bench/inkling/harness/{harness_common.py,matrix.json,matrix_runner.py}` (Inkling filename edits; D1).

Hardware: Krackan 1 APU (Zen 5, `avx2` + `avx512f` + `avx512_vnni` [M: `/proc/cpuinfo`]). 22.75 GiB LPDDR5X is shared by RAM, GTT and NPU BOs. GPU cap is 512 MiB VRAM + 11.38 GiB GTT. Swap is 11.4 GiB zram plus an 8 GiB swapfile. Live `MemAvailable` was **12.2–12.8 GiB** during this round [M: `/proc/meminfo`], so the desktop and agents already hold about 10 GiB. `/` has **21 GB free** [M: `df -h /`]. Kernel `7.2.14-arch1-1`, systemd 262; `user@1000.service` delegates `cpu memory pids` only [M: `cgroup.controllers`].

Provenance labels:

- **[M]** measured, with the command named.
- **[H]** read from source or a GGUF header, with file:line.
- **[E]** estimate, with the formula.
- **[U]** unverified. A named WP settles it before anyone relies on it.

Paths: `src/`, `tests/`, `scripts/`, `tools/` and `CMakeLists.txt` are relative to `ggml-xdna/`. `inkling:` means `~/llama.cpp-inkling` (API v3, `115deee8`). `stock:` means `~/llama.cpp` (API v2).

---

## R. Resolution of the R2 Neon review (B1–B8)

Each finding was rechecked against source or the live host this round.

| # | Verdict | Evidence checked this round | Change in r2 |
|---|---|---|---|
| B1 | **ACCEPTED**, with one citation fix | `tests/test_hax_routing.cpp:1572-1606`: `EnvScope no_t2(kEnvAllowT2, nullptr)` then `set_mode("accel")`, then `expect(supports(dev, f.dst), "ACCEL accepts plain MUL_MAT_ID at M=32")` at `:1605`. `tests/test_api_v3_hardening.cpp:575` asserts ACCEL accepts `mmid_q4k_valid` (ACCEL pass at `:655-656`). **Fix:** Neon's `:517` is a different test (`test_exec_engine_claim_checks`) that *sets* `ALLOW_T2=1` in its own scope. `:575` fails under D5=0 because `ALLOW_T2` is simply unset there. `tests/v2/CMakeLists.txt:7` globs `test_*.cpp` [H]. `scripts/cohercer.py:190-198` `XDNA_ENV_KEYS` lacks both keys [H]. op_offload: `inkling:ggml/src/ggml-backend.cpp:1401-1406` (`1.off`), `inkling:common/common.h:609` (`no_op_offload = false`), `--no-op-offload` exists [H: `inkling:common/arg.cpp:2944-2947`]. `tests/v2/test_v2_match.cpp` also mentions `MUL_MAT_ID` [H: grep]. | WP-M1 owns both test files (+ any other hit of the mandatory grep). New test goes in `tests/v2/test_moe_claim.cpp`. W1 adds the two env keys. Q7 adds a `--no-op-offload` arm. |
| B2 | **ACCEPTED, amended** (cap direction and GTT charging) | `scripts/cohercer.py:1638-1642` excludes file-backed bytes from `ram_need` [H per Neon; formula consistent with `:1640`]. Delegated controllers `cpu memory pids` [M]. **Amendment 1:** Neon's cap `max(live_MemAvailable − 1.0, min_working_set)` never binds. GTT pages are system pages and come out of the same `MemAvailable`. The cap must be `live_MemAvailable − gtt_need − 1.0`, inside a `min`. **Amendment 2:** "dmem not delegated ⇒ GTT not memcg-charged" does not follow. dmem limits device-memory regions. Whether TTM system pages are charged to the allocating memcg on 7.2 is a separate question and stays **[U]**. | New §7.1 policy. WP-M4 takes `gtt_charged`. Q6 runs a calibration launch first. With today's ~12.5 GiB available, **Qwen4 IQ2_M fails the new launch gate** (needs about 16.5 GiB live; §4.4). |
| B3 | **PARTLY DISPUTED** | `-lm/--load-mode` takes `auto|none|mmap|mlock|mmap+mlock|dio`; there is no `off` [H: `inkling:common/arg.cpp:2666-2681`]. `-lzm/--lazy-mode` takes `on|auto|off` [H: `:2685-2690`]. **Dispute:** `--no-mmap`, `--mmap` and `--mlock` **do not exist in the inkling tree** (grep of `inkling:common/arg.cpp` finds only the `-lm` help text). They exist only in stock [H: `stock:common/arg.cpp:2639,2647,2648`]. On API v3 they fail argument parsing, which is safe. `cohercer.py:1948` already rejects `--mlock` [H]. **New gap:** `-lm` and `-lzm` read `LLAMA_ARG_LOAD_MODE` and `LLAMA_ARG_LAZY_MODE` from the environment [H: `inkling:common/arg.cpp` `set_env` at `:2683,:2696`], so an inherited env value bypasses an argv-only guard. | Guard refuses `--no-mmap`, `--mlock`, `-lm/--load-mode ∈ {none, mlock, mmap+mlock, dio}`, `-lzm/--lazy-mode off`, and the same values in `LLAMA_ARG_LOAD_MODE`/`LLAMA_ARG_LAZY_MODE`, unless `--force`. The MoE preset also pins `-lm mmap -lzm on` explicitly so argv wins over env. |
| B4 | **ACCEPTED** | `inkling:ggml/src/ggml-cpu/repack.cpp`: Q4_0 `avx2` (`:4980`), Q4_K `avx2` (`:5021`), Q2_K `avx512` (`:5048`), IQ4_NL `avx2` (`:5087`), MXFP4 `avx2` (`:5109`). Q5_K/Q6_K/Q8_0 are NEON-only (`:5064-5085`, `:5119-5129`). Q1_0 is under `#if __aarch64__` (`:5130-5150`). Repack also covers `MUL_MAT_ID` [H: `:5231`, `:5251`], so CPU-moe experts of those types *are* repacked. | `repack_types` is a parameter. The x86_64 default is `{q4_0, q4_k, q2_k, iq4_nl, mxfp4}`, with `q2_k` only if `avx512f` is present. |
| B5 | **ACCEPTED** | The indexer cache uses the same `kv_size` as attention: `/* attn_kv_size */ cparams.n_ctx_seq` [H: `inkling:src/llama-model.cpp:3148`] → `inkling:src/llama-memory-hybrid-idx.cpp:26,46,66`. 1 head (`:53`), `n_embd_head_k_full = 128 · kpool_row(2) = 256` (`:56`; `qwen4exp.cpp:81`). Recurrent: `rs_size = max(1, n_seq_max)` [H: `llama-model.cpp:3153`], `ple_conv_state()` [H: `llama-hparams.cpp:283-289`], `rs_replay` [H: `llama-memory-recurrent.cpp:38,107`]. `load_mtp` defaults to false [H: `llama-model.cpp:3646,4219`; `common/common.h:612`]. Vulkan supports_op cases [H: `ggml-vulkan.cpp:17187` DSV4_HC_PRE, `:17268` LIGHTNING_INDEXER with the `q->ne[0] != 128` gate at `:17282`, `:17302` TOP_K_MASK, `:17326` GATED_DELTA_NET]. `_GGUF_PER_LAYER_SUFFIXES` has 3 entries and the cap is 64 items [H: `cohercer.py:170-174,1037`]. | Indexer = **0.083 GiB** at 32k q8_0. Recurrent formula takes `n_seq_max`. Vulkan support is [H] at Qwen4 shapes, and Q6 confirms it in the log. MTP is excluded by default. W1 adds the two suffixes. **New [U]:** the indexer cache is passed `type_v` and sets `n_embd_head_v_mla_impl = 128` (`hybrid-idx.cpp:64,69`); whether it allocates V is [U]. Upper bound +0.042 GiB at 32k; Q2 cites the answer. |
| B6 | **ACCEPTED** | `which pytest` finds nothing [M]. `python3 -m unittest discover -s tests/py -t . -p 'test_v2_budget.py'` runs 27 tests OK [M]. `tests/py/fixtures/` has only `v2_co_rates_*` and `v2_stats_*` [M]. `test_moe_preflight.py:63,89` has `_write_gguf` and `_inkling_kv_metadata` [H]. There are four build dirs [M: `ls -d build*`]. Commit lock at `CMakeLists.txt:22` [H]. I6 comment at `src/xdna-exec.cpp:281` [H]. | Every test command is `python3 -m unittest`. Q1 uses a synthetic Inkling helper. M2's test goes in `tests/v2/test_staging_stats.cpp`. Build dirs are named. D6 cites `:22`. D7 recommends gating the stats fields so I6 is not amended. |
| B7 | **ACCEPTED** | `ntfs3` [M: `findmnt`]. `read_ahead_kb = 1024` [M: sysfs]. `POSIX_MADV_RANDOM` on lazy ranges [H: `inkling:src/llama-mmap.cpp:745`]. Batched `llama_prefetch_rows` on the PLE [H: `qwen4exp.cpp:1358-1360`]. | Q6 adds a read-only 4K random-read probe (QD=1, QD=16, warn gate < 1,000 IOPS). M3 records `minflt`/`majflt`/`read_bytes`. |
| B8 | **ACCEPTED** | `tests/py/test_inkling_tuning.py` exists [M] and checks Inkling argv and env. | W1 owns it. The dry-run contract is restated per mode (§5 WP-W1). |

**Open for Round 4 Neon check:** (1) B2: is amdgpu GTT (TTM system pages) charged to the user scope's memcg on 7.2? The live-headroom gate also fails today. (2) B3: the partial dispute (`--no-mmap`/`--mlock` are absent in the API v3 tree; the env bypass is the real gap). (3) B5: whether the indexer cache allocates V.

---

## 0. Answers up front

1. **Rust buys almost no memory.** The Python CLI peaks at 32–36 MiB RSS [M: `getrusage(RUSAGE_CHILDREN)`] and is resident only in foreground `serve` [H: `scripts/cohercer.py:3090-3101`]. Daemon mode exits after `Popen(start_new_session=True)` [H: `:3031-3086`]. Weights, KV and pinned BOs (10–20 GiB) live in llama.cpp and ggml-xdna. In-process Rust is impossible without a llama.cpp change, and a backend rewrite saves no bytes.
2. **The real wins are C++ and config.** The largest is **F1**: ACCEL ggml-xdna claims `MUL_MAT_ID`, which turns evictable mmap expert pages into **pinned anon RAM**, while making **0 NPU dispatches**.
3. **"Qwen4 35B" = `Qwen4-35B-A3B`** (2026-12-04, Apache-2.0). It is a hybrid MoE with 40 blocks + 1 MTP block, 256 experts with 8 used, about 3 B active parameters, and a **10.7 GiB PLE table** read lazily from disk. `inkling:` already has `qwen4exp`.
4. **Only IQ2_M is recommended.** It runs only with lazy PLE, XDNA off, about 10.3 GiB in GTT, and file-backed CPU experts via `--n-cpu-moe`. It also needs about **16.5 GiB of live `MemAvailable` before launch**, and today's desktop state (about 12.5 GiB) fails that.
5. **The NPU gives Qwen4 about 0.** The bulk of the work is `MUL_MAT_ID` with no T1 route, about 16 rows per expert, and iq2_s/iq3_s/q8_0 types. XDNA stays **off**.
6. **The watchdog is worth having, in C++20, not Rust** (D4). GTT may sit outside memcg, and Rust would cost about 2 GB on a `/` with 21 GB free.

---

## 1. Where memory goes

### 1.1 Pools

| Pool | Evictable? | Allocator | Visible as |
|---|---|---|---|
| File-backed mmap (CPU weights with mmap, lazy PLE rows) | Yes; clean page cache | llama.cpp loader [H: `stock:src/llama-model-loader.cpp:1551-1566`] | `Cached`; charged to memcg |
| Anonymous RAM (CPU KV, compute, `XDNA_Host`, CPU_REPACK) | Only to swap/zram | llama.cpp, ggml-xdna | `AnonPages`; charged to memcg |
| Pinned anonymous (XDNA userptr BOs, XRT `host_only`) | **No** | ggml-xdna [H: `src/xdna-buffer.cpp:313-335`, `src/xdna-exec.cpp:720-840`] | `Unevictable`/`Mlocked` |
| GTT (Vulkan buffers, Vulkan_Host) | No (TTM) | ggml-vulkan | `mem_info_gtt_used`. memcg charging **[U]** (Q6 calibration) |

The r2 budget rule (`v2_budget.fits`) stays: every byte counts against RAM, and GTT bytes also count against the GTT cap. This plan adds **evictability** and a **scope** split (§7.1).

### 1.2 Estimated split per mode (WP-M3b and Q6 replace these with [M])

| Component | 27B Mode 2a, `ngl 36`, ctx 16k | Inkling Q4_K_M, XDNA on | Qwen4 IQ2_M, XDNA off, ctx 32k, `parallel 1` |
|---|---|---|---|
| Vulkan weights (GTT) | ≈ 8.7 GiB [E] | non-CPU-moe experts [E] | ≈ 9.0 GiB: dense 1.36 + output 0.51 + about 7.1 experts at `--n-cpu-moe 12` [E] |
| Host-layer weights | ≈ 6.25 GiB **pinned anon** `XDNA_Host` [E] | supported-type experts **pinned anon** (F1) | ≈ 2.9–3.2 GiB experts, **file-backed** mmap (iq2_s/iq3_s: not repackable) [E] |
| Token embedding | CPU mmap | CPU mmap | 0.50 GiB CPU mmap [H] |
| PLE | — | — | 10.73 GiB on disk, lazy; resident = touched rows [U] |
| KV + state | ≈ 1.65 GiB incl. compute [E] | q8_0 32k | KV 0.33 + indexer 0.083 (+≤0.042 V [U]) + GDN 0.063 per seq [H formula, §4.4] |
| Compute | in the above | | ≈ 0.8–1.0 GiB, mostly GTT [E] |
| XDNA staging BOs (pinned) | ≈ 0.1–0.2 GiB grow-only (F4) [E] | same | 0 |
| `.so` + XRT | tens of MiB [U] | same | 0 |
| Python CLI | 32–36 MiB fg, 0 daemon [M] | same | same |

### 1.3 Findings

**F1: ACCEL claims `MUL_MAT_ID` and pins the experts, with 0 dispatches.** [H]

- ACCEL `supports_op` accepts `MUL_MAT_ID` for supported weight types at batch ≥ `min_batch` [H: `src/ggml-xdna.cpp:1283-1313`].
- XDNA is the default buft, `get_host_buffer_type` returns `nullptr`, and `buffer_from_host_ptr`/`mmap_support` are false [H: `:993-999,1089-1097`]. So the loader's CPU-under-mmap override never fires [H: `stock:src/llama-model-loader.cpp:1212-1220`]. The weights are copied into anonymous `MAP_PRIVATE`+`MADV_HUGEPAGE` memory and imported as an `xrt::ext::bo` userptr, which pins them [H: `src/xdna-buffer.cpp:317-335`].
- The only MoE path is the opt-in T2 [H: `src/ggml-xdna.cpp:246`, `src/xdna-exec.cpp:2112`]. The default config gives 0 dispatches [M: `bench/inkling/TUNING.md:37,150`].
- The preflight models the placement but treats it as neutral [H: `scripts/cohercer.py:1688-1691`].
- **Side effect once the claim is dropped (B1):** under the default `op_offload` [H: `inkling:common/common.h:609`], the scheduler may hand a CPU-weight `MUL_MAT_ID` with batch ≥ 32 to Vulkan (`1.off`) [H: `inkling:ggml/src/ggml-backend.cpp:1401-1406`]. Each offload copies the whole `[512, 2048, 256]` expert tensor per ubatch (about 3.2 GiB per pp ubatch across the CPU-moe layers [E]) and faults in every expert page from USB on the first prefill. Split reuse caps the extra GTT at about one tensor. Q7 measures it with `--no-op-offload` A/B.
- **Fix:** C++ (WP-M1).

**F2: dense Mode 2a host layers are pinned by design** (zero-copy sub-BO [H: `src/xdna-exec.cpp:1934-1949,2244-2250`]). Steady-state size is the same as mmap; only evictability differs. Deferred probe: WP-M6.

**F3: the preflight misplaces the PLE, ignores lazy tensors, and misreads repack and fit.** [H]

- `place_moe_tensors` treats only `token_embd*` as input-layer [H: `cohercer.py:1470-1471`]. `per_layer_token_embd.weight` falls through to `vulkan0` at `ngl 99` [H: `:1472-1483`], a phantom GTT shortfall of more than 10 GiB. llama.cpp keeps it on the CPU as a `LAYER_INPUT` `GET_ROWS` tensor and reads it lazily [H: `inkling:src/llama-arch.cpp:1227`, `include/llama.h:217-221`, `src/models/qwen4exp.cpp:216-217`].
- **CPU_REPACK:** the preflight counts every CPU weight as file-backed under mmap [H: `cohercer.py:1640`]. On this x86_64 host, CPU matmul and `MUL_MAT_ID` weights of type `q4_0, q4_k, iq4_nl, mxfp4` (AVX2) and `q2_k` (AVX-512) are repacked into anon memory [H: `inkling:ggml/src/ggml-cpu/repack.cpp:4979-5118,5231`]. `q5_k, q6_k, q8_0, q1_0` are not repacked on x86 (NEON/aarch64 only, `:5064-5085,5119-5155`). `-nr/--no-repack` disables repack [H: `inkling:common/arg.cpp:2407`].
- **`--fit`** defaults to on and rewrites unset arguments [H: `inkling:common/common.h:504`, `common/arg.cpp:2864-2873`]. cohercer passes `-fit off` for MoE modes.
- **Load and lazy flags** (B3): see §7 rule 6.

**F4: XDNA staging BOs are grow-only and unreported** [H: `src/xdna-exec.cpp:734-740,786-835,2952`]. About 80–160 MiB pinned for a 27B FFN wave [E]. WP-M2 reports them, gated (D7).

**F5: the hybrid KV model overcharges GDN hybrids** [H: `cohercer.py:1489-1560`]. Qwen4 has 10 of 40 attention blocks. Qwen 3.5/3.8 dense (`qwen35`) are probably the same [U: Q2 checks their headers].

**F6: there is no runtime memory guard.** `harness_guarded_run.sh` checks once [H: `bench/inkling/harness/harness_guarded_run.sh:31-46`]. `serve` warns and launches anyway on a MoE no-fit. Fix: §7.1 scope + WP-M4; optional watchdog WP-M5.

**F7: disk and SSD.** `/` has 21 GB free [M]; IQ2_M is 25.5 GB, so the model goes on the ADATA SC610 (`/dev/sda2`, NTFS, 830 GB free). The SSD is on the `uas` driver [M per Neon: sysfs], mounted `ntfs3` [M: `findmnt -no FSTYPE`], over USB 5 Gb/s, `rotational=1`, `read_ahead_kb=1024` [M]. A copy on 2026-11-29 ran at about 20 MB/s [M: memory note]. The mount is not persistent (D2). Decode-path cost [E]:

- PLE: 16 random rows per token (`(ngram 3 − 1) · 8 heads`), 72 B each, so about 16 × 4 KiB random reads per token, and about 8,192 reads per pp512. `POSIX_MADV_RANDOM` suppresses readahead on the lazy range [H: `inkling:src/llama-mmap.cpp:745`]; rows are prefetched in one batch [H: `qwen4exp.cpp:1358-1360`].
- An evicted CPU-moe expert is catastrophic: about 96 MiB raw per token, about 3× that with 1 MiB readahead. The §7.1 floor exists to prevent it.

---

## 2. Rust: what moves, what does not

| Candidate | Memory gain | Verdict |
|---|---|---|
| CLI rewrite as a static binary | −30 MiB fg, 0 daemon [M] | No (not in this plan) |
| Preflight/fit math rewrite | 0 | No; pure Python with `unittest` coverage |
| ggml-xdna rewrite in Rust | 0 | No; full rewrite with XRT C++ FFI |
| Governor inside llama-server | — | Impossible without a llama.cpp change |
| Out-of-process readahead/prefetch helper | 0 | No. It cannot predict n-gram hashes, and `llama_prefetch_rows` already batches them [H: `qwen4exp.cpp:1360`] |
| Cold-PLE `posix_fadvise(DONTNEED)` trimmer | evictability | Only if Q6/Q7 show PLE cache evicting experts despite `MemoryHigh`. It is about 20 lines inside the watchdog, not a Rust case |
| **Watchdog `xdna-memguard`** (out of process) | Prevents OOM; GTT-aware where memcg may not be | **Yes, optional (WP-M5).** Language per D4: **C++20 recommended** (toolchain already present, 0 new bytes on `/`); Rust costs about 1.5–2.5 GB on `/` |

The watchdog needs no ggml FFI. It reads `/proc/pressure/memory`, `/proc/meminfo`, `/sys/class/drm/card*/device/mem_info_gtt_used`, and the child's `/proc/<pid>/{smaps_rollup,stat,io}`, and it signals the child's process group.

---

## 3. Fixes ranked by bytes

| # | Fix | Where | Effect | WP |
|---|---|---|---|---|
| 1 | Do not claim `MUL_MAT_ID` in ACCEL without a MoE route | `src/ggml-xdna.cpp` | All XDNA-typed CPU-moe experts become evictable (multi-GiB for Inkling [U: M3b]) | M1 |
| 2 | Qwen4 preset: XDNA off, `-lm mmap -lzm on`, `-nr`, `-fit off`, MTP off | `cohercer.py` | 10.7 GiB PLE stays file-backed; experts stay file-backed | W1 |
| 3 | Correct PLE, lazy, repack and MTP placement | Python | Removes the > 10 GiB phantom GTT | Q1 |
| 4 | Hybrid KV and state model | Python | About 0.9 GiB of phantom KV at Qwen4 32k [E] | Q2 |
| 5 | Scope policy (§7.1) + `oom_score_adj=1000` | Python launcher | Turns a desktop OOM into a server OOM; keeps hot experts resident | M4 |
| 6 | Report staging BO bytes (gated) | `src/xdna-exec.cpp` | 0.1–0.2 GiB visibility | M2 |
| 7 | Do not load ggml-xdna where dispatches are 0 | config | `.so` + XRT (tens of MiB) | M3b measures; r2 WP-34 decides |
| 8 | No-copy `XDNA_Host` | C++ | Evictability only | M6 (deferred) |

---

## 4. Qwen4 35B

### 4.1 Identity

- Target: `Qwen/Qwen4-35B-A3B`, `model_type: "qwen4_moe"` [M: config.json fetched in r1]. About 56.4 B parameters including the PLE [H: bartowski `layout.json`].
- Alternatives the user may have meant: `Qwen3.5-35B-A3B` or `Qwen3.6-35B-A3B` (`qwen35moe`, stock tree). The preset glob must not match them (W1 test).

### 4.2 Architecture [H: GGUF header, bartowski IQ2_M, first 32 MiB via HTTP Range]

| Key | Value |
|---|---|
| arch | `qwen4exp`; `block_count = 41` (40 + MTP `blk.40`) |
| width | `embedding_length = 2048`; hyper-connections `count = 4`, `low_rank = 256` |
| layers | `full_attention_interval = 4`: 30 GDN + 10 QSA |
| attention | 16 Q heads, 2 KV heads, K = V = 256; indexer 4 heads × 128, `top_k = 2048`, `compress_ratios = 4` on QSA |
| GDN | `ssm.state_size = 128`, `group_count = 16`, `time_step_rank = 32`, `inner_size = 4096`, `conv_kernel = 4` |
| MoE | 256 experts, 8 used, `expert_ff = 512`, shared 512; separate `ffn_gate_exps`/`ffn_up_exps` |
| PLE | `per_layer_token_embd.weight [128, 160,003,584]` iq4_nl = 10.73 GiB; `ple.layers=[1]`, `ngram_size=3`, `heads_per_ngram=8` |
| vocab | 248,320 |
| Vulkan ops | DSV4_HC_PRE/POST (`hc==4`, F32), LIGHTNING_INDEXER (head 128, q8_0 K), TOP_K_MASK, GATED_DELTA_NET (`S_v==128`), `MUL_MAT_ID` iq2_s/iq3_s/iq4_xs: all have supports_op cases that pass at these shapes [H: `inkling:ggml/src/ggml-vulkan/ggml-vulkan.cpp:17187-17338`]. Q6 confirms in the log that there is no CPU fallback |

### 4.3 llama.cpp support

- `inkling:` (`115deee8`) has `LLM_ARCH_QWEN4EXP` [H: `src/llama-arch.cpp:49`], and its keys and tensor names match the header [H: r1 diff]. Drift risk: `qwen4exp.cpp:168-171` maps `case 48` to A3B (draft-era layer count) [H per Neon]. Q6 coherence and Q7 perplexity are required.
- `stock:` has no `qwen4exp`. Mainline support is #33626.
- Uses `inkling:` + `build-v3/`. A tree update is D6.

### 4.4 Fit math

**Budgets** [E, r2 rules]:

- `uma_budget` = 22.75 − 3.5 desktop floor − 1.0 margin = **18.25 GiB** (this assumes the desktop holds ≤ 3.5 GiB).
- GTT = 11.38 − 0.5 guard [H: `cohercer.py:1346`] = **10.88 GiB**.

**Quant table** (IQ2_M is exact [H]; the rest are [E] from `layout.json` minus PLE):

| Quant | File | PLE | Non-PLE | Verdict |
|---|---|---|---|---|
| IQ2_XS | 23.6 GB | 10.74 q4_0 | 11.22 | fits |
| **IQ2_M** | 25.5 GB | 10.73 iq4_nl | **13.03** (≈ 12.5 without `blk.40`) | **recommended** |
| Q2_K | 26.3 GB | 10.74 q4_0 | 13.77 | fits on paper; q2_k/q4_k experts repack to anon unless `-nr`, and q4_k is XDNA-claimable |
| IQ3_XXS | 27.9 GB | 10.74 iq4_nl | 15.25 | **high thrash risk**: < 0.8 GiB left for PLE cache; gated (D3) |
| Q3_K_M and up | ≥ 29.7 GB | | ≥ 16.9 | no |

**IQ2_M composition** [H]: experts 10.63 (including `blk.40` q4_0 experts), dense 1.36, `token_embd` 0.50, `output` 0.51, MTP non-expert 0.03, PLE 10.73. With `load_mtp=false` (default [H: `inkling:src/llama-model.cpp:3646,4219-4221`]), `blk.40` is skipped (about −0.5 GiB). Q7's `draft-mtp` arm adds about **+0.5 GiB GTT**, because `blk.40` lands on the GPU at `-ngl 99`.

**KV and state** at ctx 32k, q8_0 (1.0625 B/elem) [H formulas, B5]:

- Attention KV: 10 layers · 2 heads · (256+256) · 1.0625 · ctx = 10.9 KiB/token → **0.33 GiB** at 32k.
- Indexer K: 10 · 1 head · 256 · 1.0625 · ctx → **0.083 GiB** at 32k (0.332 at 128k; 0.156 at f16). V allocation [U]: ≤ +0.042 GiB.
- GDN state per sequence: `s` 30 · 128 · 4096 · 4 B = 60 MiB, plus `r` 30 · 3 · (4096 + 2·16·128) · 4 B = 2.8 MiB, giving **62.8 MiB × n_seq_max** (`rs_size = max(1, n_seq_max)` [H: `llama-model.cpp:3153`]). cohercer's default `parallel 4` would make this 0.25 GiB, so the preset sets **`parallel 1`**.
- Extras: `ple_conv_state() = (ple_conv_kernel − 1) · ngram · hc_mult · n_embd` floats on PLE layer 1 [H: `llama-hparams.cpp:283-289`]; `ple_conv_kernel` from the header [U: Q0 fixture]. `rs_replay` pending columns only when spec/MTP is on [H: `llama-memory-recurrent.cpp:38,107`].

**GTT need (IQ2_M, `-ngl 99`, no MTP)** [E]: dense 1.36 + output 0.51 + KV/indexer/state 0.48 + compute about 0.8 + GPU experts. Total experts without `blk.40` ≈ 10.1 GiB, ≈ 0.253 GiB per block. With **`--n-cpu-moe 12`**, about 3.0 GiB stays on the CPU and `gtt_need ≈ 3.15 + 7.1 ≈ 10.3 GiB` (≤ 10.88). Q1/Q2 compute the exact value; the expected band is `--n-cpu-moe` 11–13.

**Scope need (§7.1)** [E]: `anon_need` 0.5 (`MOE_RAM_MARGIN_BYTES`, CPU-side compute and stacks) + `hot_cpu_file` 3.0 experts + 0.5 `token_embd` = **4.0 GiB**. Floor = 4.0 + 1.0 = **5.0 GiB** (Neon's 5.2 used 3.7 GiB hot file; the gate uses Q1's exact number).

**Live launch gate** (§7.1): `MemAvailable_live ≥ gtt_need + floor + 1.0 ≈ 10.3 + 5.0 + 1.0 = 16.3 GiB` (≈ 16.5 with error). **Today: 12.2–12.8 GiB → Q6 cannot start** until about 4 GiB of desktop/agent memory is freed. Moving experts between GTT and CPU does not help, because the total is the same.

**PLE working set** [U]: grows with the distinct n-grams seen; it is evictable. Q6 measures it. IQ3_XXS is allowed only if Q6 shows the IQ2_M PLE resident set < 500 MiB under the scope.

### 4.5 Quant recommendation

- **Primary: bartowski IQ2_M.** Experts are iq2_s/iq3_s/iq4_xs [H: histogram], none XDNA-claimable or x86-repackable, so CPU-moe experts stay file-backed even without `-nr`. `-nr` is kept for safety on other quants.
- **Stretch: IQ3_XXS** only under the D3 gate.
- **Not:** Q3_K_M and up. mmproj off.
- **Source:** bartowski single file with embedded MTP. The ggml-org Q2_K uses sidecar shards.

### 4.6 NPU eligibility

Routed experts are `MUL_MAT_ID` with iq2_s/iq3_s, no T1 route, and types outside `XDNA_WEIGHT_TYPES` [H: `cohercer.py:186`]. The shared expert and output are q8_0, which XDNA rejects [H: `src/ggml-xdna.cpp:1132`]. Dense tensors sit on Vulkan at `-ngl 99`. At pp512 each expert sees about 16 rows, below `XDNA_DEFAULT_MIN_BATCH = 32` [H: `src/xdna_common.hpp:45`]. **XDNA off. 0 dispatches is the expected, recorded outcome.**

### 4.7 Preset (implemented in W1)

```python
"qwen4-35b": {
    "name": "qwen4-35b",
    "preferred_filename": "Qwen4-35B-A3B-IQ2_M.gguf",
    "globs": ("*Qwen4-35B-A3B*.gguf",),   # must not match Qwen3.x-35B-A3B, mmproj-*, mtp-* sidecars
    "profile": None, "xdna": False,        # §4.6
    "llama_tree": "inkling",               # inkling: + ggml-xdna/build-v3 (§4.3)
    "ngl": 99, "ctx": 32768, "ctx_force_above": 131072,
    "parallel": 1,                         # GDN state scales with n_seq_max (§4.4)
    "kv_type": "q8_0", "ubatch": 512, "batch": 2048, "flash_attn": "on",
    "moe": True,                           # --n-cpu-moe from the Q1/Q2 preflight
    "load_mode": "mmap",                   # explicit -lm mmap: argv beats LLAMA_ARG_LOAD_MODE
    "lazy_mode": "on",                     # explicit -lzm on: argv beats LLAMA_ARG_LAZY_MODE
    "no_repack": True,                     # -nr
    "fit": "off",                          # -fit off
    "load_mtp": False,                     # blk.40 skipped; Q7 decides draft-mtp
    "requires_mmap": True,                 # §7 rule 6 guard, argv and env
    "mmproj": False, "spec": None,
    "threads": "auto", "cpu_affinity": "auto",
    "alias": "qwen4-35b-a3b",
}
```

---

## 5. Work packages

Every WP has one builder and a reviewer from a different model family (roster: §6). "No model" means no GGUF tensor data is loaded.

**Test commands** (run from `ggml-xdna/`):

- Python: `python3 -m unittest discover -s tests/py -t . -p '<file>'`. Full suite: `python3 -m unittest discover -s tests/py -t .`.
- C++: `cmake --build <dir> -j 4 && ctest --test-dir <dir> --output-on-failure`.

**Build dirs** for any C++ WP, built **one at a time** under `flock /tmp/inkling-model.lock`:

| Dir | API | Used by |
|---|---|---|
| `build/` | v2 (`stock:`) | cohercer API v2 modes [H: `cohercer.py:324-334`] |
| `build-v3/` | v3 (`inkling:`) | cohercer Inkling and Qwen4 modes |
| `build-v2-api2/` | v2 | v2 tests (`tests/v2`) |
| `build-v2-api3/` | v3 | v2 tests (`tests/v2`) |

### Group A: parallel, no model, file-disjoint

| WP | Title | Files (exclusive) | Depends |
|---|---|---|---|
| M1 | Gate the `MUL_MAT_ID` claim | `src/ggml-xdna.cpp`, `src/xdna_common.hpp`, `tests/test_hax_routing.cpp`, `tests/test_api_v3_hardening.cpp`, new `tests/v2/test_moe_claim.cpp`, plus any other file hit by the M1 grep (declared before editing) | — |
| M2 | Staging BO accounting (gated) | `src/xdna-exec.cpp`, new `tests/v2/test_staging_stats.cpp` | — (builds after M1) |
| M3 | Memory census tool | new `scripts/mem_census.py`, `tests/py/test_mem_census.py`, `tests/py/fixtures/census/*` | — |
| M4 | Guarded launcher builder | new `scripts/launch_guard.py`, `tests/py/test_launch_guard.py` | — |
| Q0 | Remote GGUF header fixture | new `scripts/gguf_remote_header.py`, `tests/py/fixtures/qwen4_35b_a3b_iq2_m.header.json`, `tests/py/test_gguf_remote_header.py` | network |
| Q1 | Placement model v2 | new `scripts/moe_place.py`, `tests/py/test_moe_place.py` | Q0 fixture |
| Q2 | Hybrid KV and state model | new `scripts/hybrid_kv.py`, `tests/py/test_hybrid_kv.py` | Q0 fixture |

No file appears in two rows. `tests/CMakeLists.txt` and `tests/v2/CMakeLists.txt` are untouched, because `tests/v2` globs `test_*.cpp` [H: `tests/v2/CMakeLists.txt:7`].

### Group B: one owner, after D1

| WP | Title | Files | Depends |
|---|---|---|---|
| W1 | Wire Q1/Q2/M4 into `cohercer.py`; `qwen4-35b` preset; README | `scripts/cohercer.py`, `tests/py/test_cohercer_cli.py`, `tests/py/test_moe_preflight.py`, `tests/py/test_inkling_tuning.py`, `README.md` | Q1, Q2, M4, D1, D5 |

### Group C: hardware/model-gated, strictly serial, §7 rules

| WP | Title | Depends |
|---|---|---|
| M3b | Census: 9B 2a, 27B 2a, Inkling XDNA on/off (only fitting quants) | M1, M3, (M2 for staging bytes) |
| Q5 | Download IQ2_M to SSD, sha256 | D2, D3 |
| Q6 | SSD probe, calibration launch, first load | Q5, W1, M4, live gate |
| Q7 | Bench sweep, op-offload A/B, MTP, PPL | Q6 |
| M5 | (optional) `xdna-memguard` | M4, D4 |
| M6 | (deferred) no-copy probe | M3b |

### WP details

**WP-M1: gate the `MUL_MAT_ID` claim** (C++, no model)

- **First:** `grep -rn "MUL_MAT_ID" tests/ tests/v2/ tests/py/`. List every assertion that depends on ACCEL accepting `MUL_MAT_ID` without T2. Known: `test_hax_routing.cpp:1605`, `test_api_v3_hardening.cpp:575`. Check `tests/v2/test_v2_match.cpp`. Declare any extra file in the WP log before editing it.
- **Do:**
  - Add `XdnaConfig::claim_mul_mat_id` from `GGML_XDNA_CLAIM_MUL_MAT_ID`. Default per D5 (recommended 0). The claim is forced on when `GGML_XDNA_ALLOW_T2=1`.
  - In ACCEL `supports_op` (`src/ggml-xdna.cpp:1283`), return false for `MUL_MAT_ID` when the flag is off. IGPU is unchanged. Log one INFO line at init.
- **Existing tests (D5=0):**
  - `test_hax_routing.cpp:1605`: under the existing `EnvScope no_t2`, add `EnvScope` unsetting `GGML_XDNA_CLAIM_MUL_MAT_ID` and assert ACCEL **rejects**. Then set it to `1`, `reload_from_env()`, and assert **accepts**. Keep the `:1606` M=8 rejection.
  - `test_api_v3_hardening.cpp:575`: branch on `accel`. IGPU keeps the accept. ACCEL with an explicit unset of `CLAIM` and `ALLOW_T2` → reject; with `CLAIM=1` → accept. Use `EnvRestore` for both keys.
- **New `tests/v2/test_moe_claim.cpp`** (`no_alloc` ctx, no XRT):
  - (a) ACCEL + env unset: Q4_K `MUL_MAT_ID` batch 512 is rejected;
  - (b) `CLAIM=1`: v1.0.3 answer;
  - (b2) unset + `ALLOW_T2=1`: v1.0.3 answer;
  - (c) `MUL_MAT` answers are identical in all settings;
  - (d) VmPeak ≤ 250 MiB.
  - Toggle with `setenv` + `xdna::XdnaConfig::reload_from_env()` (`test_hax_routing.cpp:109-113` pattern).
- **Accept:**
  - CTest green in all four build dirs (§5 table);
  - the only changed assertions are the ones declared above;
  - `nm -D libggml-xdna.so` shows no new exported symbols.

**WP-M2: staging BO accounting** (C++, no model)

- **Do:**
  - Track current and peak bytes of `ring`, `batch_slots`, `a_pool` and instruction BOs.
  - Emit `staging_bytes_now` and `staging_bytes_peak` in the stats JSON **only when** `v2_coexec` is on **or** `GGML_XDNA_STATS_STAGING=1` (D7 option a). The `!v2_on` branch at `src/xdna-exec.cpp:281-284` stays byte-identical, so I6 holds unchanged.
  - No behavior change. Trimming is a later WP if M3b shows a peak > 256 MiB.
- **Test:** new `tests/v2/test_staging_stats.cpp` (no XRT). Default env: the JSON has no `staging_` keys and is byte-identical to a captured v1.0.3 sample. With the env flag: both keys present and 0.
- **Accept:**
  - CTest green in all four dirs;
  - `python3 -m unittest discover -s tests/py -t . -p 'test_profiles_and_eval.py'` and `-p 'test_v2_split_table.py'` pass (stats readers);
  - VmPeak ≤ 250 MiB.

**WP-M3: memory census tool** (Python, no model)

- **Do:** `scripts/mem_census.py --pid PID [--interval S] [--out JSON]`: pure parsers plus a thin sampler. Per sample it records:
  - `/proc/PID/smaps` grouped into anon, file-backed by path (GGUF vs other), `[heap]`, `/dev/accel/*`, `/dev/dri/*`, and `Locked`;
  - `/proc/PID/stat` fields 10 `minflt` and 12 `majflt` (as deltas);
  - `/proc/PID/io` `read_bytes`;
  - `/proc/meminfo` `MemAvailable`, `Cached`, `AnonPages`, `Unevictable`, `Mlocked`, `SwapFree`;
  - `mem_info_gtt_used`/`vram_used`;
  - `drm-memory-*` from `/proc/PID/fdinfo/*`;
  - `/proc/pressure/memory`;
  - if `--cgroup PATH` is given: `memory.current`, `memory.swap.current`, `memory.events`.
- **Output:** JSON with min/max/last per field and a pools summary shaped like §1.2, plus `majflt_per_s` and `read_mib_per_s`.
- **Tests:** parse committed fixture text under `tests/py/fixtures/census/`. Capture it from a small process (`python3 -c` with an anonymous mmap) and from hand-written `stat`/`io`/`memory.events` samples.
- **Accept:** `python3 -m unittest discover -s tests/py -t . -p 'test_mem_census.py'` passes. Tool RSS ≤ 40 MiB [M by test via `resource`].

**WP-M4: guarded launcher builder** (Python, no model)

- **Do:** pure functions in `scripts/launch_guard.py`:
  - `scope_limits(uma_budget, gtt_need, mem_available_live, anon_need, hot_cpu_file, *, margin=1 GiB, gtt_charged=False, swap_max=2 GiB) -> Limits | Refusal`, implementing §7.1 exactly.
  - `build_guarded_argv(argv, limits, *, oom_score_adj=1000, scope_name=...) -> list[str]`. It returns `systemd-run --user --scope --quiet -p MemoryHigh=<B> -p MemoryMax=<B> -p MemorySwapMax=<B> -p OOMPolicy=kill -- sh -c 'echo 1000 > /proc/self/oom_score_adj && exec "$@"' sh <argv...>`.
  - Calibration variant `calibration_limits(uma_budget)`: `MemoryHigh=infinity`, `MemoryMax=uma_budget`, `MemorySwapMax=2G` (Q6 step 2).
  - Fallback when `systemd-run --user` is unavailable: the oom wrapper only, with a flag the caller prints.
- **Docstring records:** memcg charges anon + page cache; GTT charging is [U] (`gtt_charged` selects the formula); `MemorySwapMax=0` only for leak soak tests.
- **Tests:**
  - Qwen4, uma cap binds: `(18.25, 10.3, 20.0, 0.5, 3.5)` → High 6.95 GiB / Max 7.95 GiB / Swap 2 GiB;
  - Qwen4, live cap binds: `(18.25, 10.3, 17.0, 0.5, 3.5)` → High 4.7 GiB / Max 5.7 GiB (matches §7.1);
  - live-cap binding: `MemAvailable 12.5` → Refusal naming the shortfall;
  - `gtt_charged=True` → Max = scope_phys + gtt_need;
  - argv shape, byte rendering, quoting of args with spaces, fallback path, no I/O at import.
- **Accept:** `python3 -m unittest discover -s tests/py -t . -p 'test_launch_guard.py'` passes; zero subprocesses spawned in tests (mocked).

**WP-Q0: remote GGUF header fixture** (Python, network, no model)

- **Do:** `scripts/gguf_remote_header.py URL --max-bytes 33554432 --out JSON`.
  - Fetch one HTTP Range request into a fresh temp dir.
  - Parse with `cohercer.read_gguf_model_tensors` (imported read-only), under `python3 -I`.
  - Drop `tokenizer.*` and write `{source_url, metadata, tensors}`.
  - Fail clearly if the header exceeds the range, with no retry. Send no user-identifying headers.
- **Commit:** the IQ2_M fixture (a few hundred KiB). It must include `ple_conv_kernel` if present, and the full `attention.recurrent_layers`/`compress_ratios` arrays.
- **Accept:**
  - `general.architecture == "qwen4exp"`, 912 tensors, PLE nbytes 11,520,258,048, summed weights 23.76 GiB;
  - `python3 -m unittest discover -s tests/py -t . -p 'test_gguf_remote_header.py'` passes offline.

**WP-Q1: placement model v2** (Python, no model)

- **Do:** `moe_place.place_tensors(tensors, meta, *, n_cpu_moe, ngl, mmap, no_host, lazy_mode, load_mtp=False, xdna_types, claim_mul_mat_id, repack, repack_types=host_repack_types()) -> pools`.
  - `pools` are bytes for `vulkan0`, `vulkan_host`, `xdna_host_pinned`, `cpu_repack_anon`, `cpu_anon`, `cpu_file`, `lazy_file`, plus `hot_cpu_file`.
  - `host_repack_types()` reads `/proc/cpuinfo` flags once (injectable for tests). On x86_64 it returns `{q4_0, q4_k, iq4_nl, mxfp4}`, plus `q2_k` if `avx512f`. On aarch64 it returns the NEON set from `repack.cpp`.
- **Rules:**
  - Input-layer tensors (`token_embd`, `per_layer_token_embd`, `tok_embd_per_layer`, an explicit list) go to the CPU.
  - Lazy when `mmap` and the arch marks the tensor (Qwen4: `per_layer_token_embd`) and (`lazy_mode == "on"` or (`auto` and > 4 GiB)).
  - Experts go to `xdna_host_pinned` only if `claim_mul_mat_id` and the type is XDNA-claimable.
  - CPU `MUL_MAT`/`MUL_MAT_ID` weights of a type in `repack_types` go to `cpu_repack_anon` when `repack`. `GET_ROWS` tensors are never repacked.
  - `blk.{n_layer}` (MTP) is skipped unless `load_mtp`.
  - Without mmap, CPU weights are `cpu_anon` and nothing is lazy.
- **Tests** (Q0 fixture plus a **synthetic Inkling header** built with the `test_moe_preflight.py:63-112` helpers `_write_gguf`/`_inkling_kv_metadata`, copied into the test module, not imported across tests):
  - PLE never in `vulkan0`; lazy+mmap → `lazy_file`; no mmap → `cpu_anon`;
  - Inkling with `claim_mul_mat_id=True` matches the old `place_moe_tensors` `xdna_host` bytes exactly; with False those bytes move to `cpu_file`;
  - x86 type set: q6_k CPU weight → `cpu_file`; q4_k → `cpu_repack_anon`; q2_k needs `avx512f`;
  - `load_mtp=False` drops `blk.40`.
- **Accept:** the unittest file passes; old-function outputs are unchanged for non-PLE inputs.

**WP-Q2: hybrid KV and state model** (Python, no model)

- **Do:** `hybrid_kv.estimate(meta, ctx, kv_type, n_seq_max, ubatch, spec_n_max=0) -> {kv_bytes, indexer_bytes, recurrent_bytes, ple_conv_bytes, attn_layers}`.
  - It reads `attention.recurrent_layers` (or `full_attention_interval`), `head_count_kv`, `key_length`, `value_length`, `ssm.*`, `attention.indexer.*` and the PLE keys.
  - Each formula carries a source comment with file:line: `llama-memory-hybrid-idx.cpp:26-66`, `llama-model.cpp:3142-3155`, `llama-hparams.cpp:208-289`, `llama-memory-recurrent.cpp:38-148`.
  - Settle the indexer V question (does `type_v` allocate?) and cite the answer.
- **Tests:**
  - Qwen4 fixture: `attn_layers == 10`;
  - KV at 32k q8_0 within ±2% of `10·2·512·1.0625·32768`;
  - indexer at 32k q8_0 within ±2% of `10·256·1.0625·32768` (+V if allocated);
  - recurrent with `n_seq_max=1` within ±5% of 62.8 MiB, and scaling with `n_seq_max=4`;
  - a dense fixture equals today's `compute_kv_cache_bytes`.
- **Accept:** `python3 -m unittest discover -s tests/py -t . -p 'test_hybrid_kv.py'` passes.

**WP-W1: cohercer integration and `qwen4-35b` preset** (Group B)

- **Do:**
  - Route the MoE preflight through Q1/Q2. Add the §4.7 preset and inkling-tree selection.
  - Emit `-lm mmap -lzm on -nr -fit off` for Qwen4. All MoE modes get `-fit off`.
  - Implement the §7 rule 6 guard for argv **and** `LLAMA_ARG_LOAD_MODE`/`LLAMA_ARG_LAZY_MODE`, unless `--force`.
  - Add `GGML_XDNA_CLAIM_MUL_MAT_ID` and `GGML_XDNA_ALLOW_T2` to `XDNA_ENV_KEYS` (`cohercer.py:190-198`), so they are dropped from the child when XDNA is off.
  - Set `GGML_XDNA_CLAIM_MUL_MAT_ID=0` explicitly in every MoE mode that loads XDNA.
  - Add `.attention.recurrent_layers` and `.attention.compress_ratios` to `_GGUF_PER_LAYER_SUFFIXES` (`:170-174`).
  - Launch `serve` through `launch_guard` with §7.1 limits. **Refusal applies only to MoE presets (Inkling, Qwen4)**: they refuse when `scope_phys < anon_need + hot_cpu_file + 1.0 GiB` or the live gate fails. Dense modes (27B, 9B) get the guard prefix with `hot_cpu_file = 0` and `anon_need` from the existing `v2_budget` RAM figure; on a gate miss they **warn, not refuse**, unless `--guard-strict`.
  - The live `MemAvailable` reader is an injectable function. Every dry-run test mocks it (including existing `test_inkling_tuning.py` and `test_cohercer_cli.py` cases), so no test depends on host memory.
  - Inkling and Qwen4 refuse a no-fit launch unless `--force`.
  - `--guard-calibrate` selects `calibration_limits`. `--guard-swap BYTES` overrides `MemorySwapMax`.
  - One README line per mode.
- **Dry-run contract (tests):**
  - **All modes:** `MemAvailable` is mocked; results never depend on host memory.
  - **27B and 9B:** argv unchanged except the guard prefix; a gate miss warns, never refuses.
  - **Inkling:** guard prefix + `-fit off` + env `GGML_XDNA_CLAIM_MUL_MAT_ID=0`; nothing else changes. Update `test_inkling_tuning.py` to match.
  - **Qwen4** (Q0 fixture via a monkeypatched header reader, `MemAvailable` mocked at 17.5 GiB):
    - no XDNA env;
    - `-lm mmap -lzm on -nr -fit off -c 32768 -np 1` (or the existing parallel flag);
    - `--n-cpu-moe` in 11..13;
    - the `systemd-run` prefix with MemoryHigh/Max/SwapMax/OOMPolicy.
  - **Qwen4 with `MemAvailable` mocked at 12.5 GiB:** refuses with the shortfall in the message.
  - **Guard:** each of `--no-mmap`, `--mlock`, `-lm none|mlock|mmap+mlock|dio`, `-lzm off`, `--lazy-mode off`, and env `LLAMA_ARG_LOAD_MODE=none`/`LLAMA_ARG_LAZY_MODE=off` is refused without `--force`.
  - **Globs:** `Qwen3.6-35B-A3B-Q4_K_M.gguf`, `mtp-Qwen4-35B-A3B-Q4_0.gguf` and `mmproj-Qwen4-35B-A3B-f16.gguf` are not selected.
- **Accept:** the full `python3 -m unittest discover -s tests/py -t .` passes.

**WP-M3b: census runs** (gated): For each mode that fits, start it under §7, run pp512 + tg128, and run `mem_census.py --cgroup` throughout. Fill §1.2 with [M] and write `docs/notes/`. This settles F1 bytes for Inkling and the XDNA runtime size. **Accept:** min `MemAvailable` ≥ 1.0 GiB per run; JSON committed.

**WP-Q5: download** (gated on D2, D3)

- Before: SSD mounted `ntfs3`; free ≥ file + 2 GB.
- `hf download bartowski/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-IQ2_M.gguf --local-dir "<SSD>/models"`. Check sha256 against the LFS pointer. Symlink into `~/models`.
- Write only the new model file to the SSD. Do not run it during a build or another model run.

**WP-Q6: SSD probe, calibration, first load** (gated)

1. **Preconditions (no model):**
   - `findmnt -no FSTYPE` = `ntfs3`;
   - `readlink /sys/block/sda/device/../../driver` (or `lsusb -t`) shows `uas`;
   - `systemd-run --user --scope -p OOMPolicy=kill true` succeeds (otherwise drop the property and record it);
   - live gate: `MemAvailable ≥ gtt_need + floor + 1.0` (≈ 16.3–16.5 GiB).
2. **SSD probe (read-only on the existing GGUF):**
   - Sequential: `dd if=<gguf> of=/dev/null bs=1M count=1024 iflag=direct`.
   - 4K random read: `pread` at QD=1 and QD=16. Use 4,096 non-repeating 4 KiB-aligned offsets inside the PLE byte range, from a small `python3 -I` script with `os.posix_fadvise(..., POSIX_FADV_DONTNEED)` on each range before reading. If `fio` is used, it must have `--readonly`. No `drop_caches` (that needs sudo). O_DIRECT on `ntfs3` is [U]; fall back to fadvise.
   - Gate: **warn if QD=16 < 1,000 IOPS** (> 16 ms/token PLE floor). Record IOPS and p50/p99 latency.
3. **Calibration launch:** `cohercer serve --preset qwen4-35b --guard-calibrate -c 4096`, census with `--cgroup`.
   - Record `memory.current` vs `mem_info_gtt_used` over the load.
   - If `memory.current` grows by about the GTT bytes → set `gtt_charged=True` as the cohercer default and record it [M].
   - Otherwise keep `False`.
   - §7 rule 5 stop rule applies throughout.
4. **First guarded load:** `-c 4096`, then a short chat and a 512-token prompt. **Accept:**
   - loads on `build-v3`; coherent output;
   - min `MemAvailable` ≥ 1.0 GiB; `Unevictable` delta ≤ 64 MiB; GTT ≤ 10.88 GiB;
   - PLE resident size and `majflt`/`read_bytes` deltas for pp512 and tg recorded;
   - no unexpected CPU fallback in the log (DSV4_HC, LIGHTNING_INDEXER, TOP_K_MASK, GDN on Vulkan);
   - zero `memory.events` `oom_kill`.
- Load or key mismatch → stop and raise D6.

**WP-Q7: bench** (gated)

- `llama-bench` pp512/tg128 at the preflight `--n-cpu-moe` and at ±2/±4, three repeats each, under the guard.
- **`--no-op-offload` A/B** at the preflight value: pp512, tg128, `majflt`, `read_bytes`, GTT peak.
- `--spec-type draft-mtp --spec-draft-n-max 2` with `load_mtp` on: tg check. Budget +0.5 GiB GTT (re-run the preflight with `load_mtp=True` first; skip if it does not fit).
- Perplexity on 32 fixed wikitext chunks.
- **Accept:** numbers recorded with their exact commands. MTP becomes default only if tg ≥ 1.2× and greedy output is identical. `--no-op-offload` becomes the preset default only if pp512 is not worse by > 5% and `read_bytes` is lower.

**WP-M5: `xdna-memguard`** (optional, per D4)

- **D4(a) C++20:** new standalone `tools/memguard/xdna-memguard.cpp` + `tools/memguard/CMakeLists.txt`, plus a one-line `add_subdirectory(tools/memguard)` in the top `CMakeLists.txt` (owned by M5). It **must not** link `ggml-xdna-objs` or XRT. The `tools/v2/*.cpp` glob [H: `CMakeLists.txt:253-258`] links `ggml-xdna-objs`, which would break the RSS gate under `mlockall`.
- **D4(b) Rust:** new top-level `tools/memguard/` crate, `musl`, deps `libc` only.
- **Behavior:**
  - `mlockall(MCL_CURRENT|MCL_FUTURE)`. Check `RLIMIT_MEMLOCK` (`unlimited` in the login shell [M]; it may differ under a systemd user unit) and fail soft without the lock.
  - Poll every 100 ms: PSI `some avg10`, `MemAvailable`, GTT used, and the scope's `memory.current`.
  - Configurable triggers (default: `MemAvailable < 1.0 GiB` or GTT > 10.88 GiB) → SIGTERM to the child process group, SIGKILL after 3 s.
  - JSONL event log.
  - Optional `posix_fadvise(DONTNEED)` of the PLE range, behind a flag, used only if Q7 shows expert eviction.
- **Tests:** parser unit tests with fixtures; integration against a `sleep` child with a fake `/proc` root.
- **Accept:**
  - binary ≤ 2 MiB; RSS ≤ 4 MiB [M];
  - `ctest` or `cargo test` green;
  - no change to llama.cpp or ggml-xdna sources.

**WP-M6: no-copy probe** (deferred): Test whether `xrt::ext::bo` accepts a read-only `MAP_PRIVATE` file mapping on amdxdna. Open it only if M3b shows dense-host evictability matters.

---

## 6. Execution roster

Agents:

- **H**: Hydrogen, `antigravity` / `gemini-4-hydrogen`.
- **DP**: DeepSeek Pro, `opencode` / `deepseek/deepseek-v4-pro`.
- **DF**: DeepSeek Flash, `commandcode` / `deepseek/deepseek-v4.1-flash`. Runs in file-only auto-accept mode, never dont-ask. It does not run tests itself; its reviewer runs them.
- **L-N**: Luna 6 notes.
- **L1/L2**: Luna 6 reviewers, codex #1 and codex #2, on different subscriptions (gyan / notesiitm), cross-checking each other on W1.

| Phase | WP | Builder | Reviewer / test runner | Serialization notes |
|---|---|---|---|---|
| Prep | D1–D7 | User | — | D1 blocks W1; D5 before M1 merges |
| A | Q0 (needs network) | **H** | L2 | Start first; Q1/Q2 wait on its fixture |
| A | M1 | **DP** | L1 | Builds 4 dirs serially under the lock |
| A | M2 | **DP** (after M1's builds finish) | L1 | Same agent as M1, so builds never overlap |
| A | Q1 | **DP** (in parallel with its own C++ builds) | L2 | After Q0 |
| A | M3 | **DF** | L2 runs `unittest` | Stdlib only |
| A | M4 | **DF** | L1 runs `unittest` | Zero subprocesses in tests |
| A | Q2 | **DF** | L2 runs `unittest` | After Q0; cites llama.cpp file:line |
| B | W1 | **H** | L1 **and** L2 (independent) | After D1 and Group A sign-off |
| C | M3b, Q5, Q6, Q7 | **H** (sole runner, `flock`) | L1 (safety, logs, census JSON) | One model process at a time; no builds during runs |
| Opt | M5 | **DP** | L1 | After M4, D4 |
| Cont. | Notes: §1.2 [M] ledger, Q6/Q7 tables, session notes | **L-N** | — | Writes only `ggml-xdna/docs/notes/` and vault notes; never code |

Reviewer load is disjoint: L1 = M1, M2, M4, Group C, M5; L2 = Q0, Q1, Q2, M3. Both review W1.

---

## 7. Memory safety rules for anyone running a model

### 7.1 Scope policy (replaces r1 `MemoryMax = ram + 1 GiB`, `MemorySwapMax = 0`)

All values are bytes. `uma_budget` = 18.25 GiB unless config overrides it. `margin` = 1.0 GiB.

```
gtt_need      = Q1 vulkan0 + vulkan_host + Q2 GPU-resident KV/state + compute
anon_need     = Q1 cpu_anon + cpu_repack_anon + xdna_host_pinned + MOE_RAM_MARGIN_BYTES
hot_cpu_file  = Q1 hot_cpu_file   (CPU-moe experts + token_embd; excludes lazy PLE)
scope_phys    = min(uma_budget - gtt_need,
                    MemAvailable_live - gtt_need - margin)
refuse unless   scope_phys >= anon_need + hot_cpu_file + margin
MemoryHigh    = scope_phys - margin
MemoryMax     = scope_phys            (+ gtt_need if Q6 found gtt_charged)
MemorySwapMax = 2 GiB default, --guard-swap; 0 only for leak/soak tests
OOMPolicy     = kill
oom_score_adj = 1000
```

Qwen4 IQ2_M example [E]: `scope_phys = min(7.95, MemAvailable − 11.3)`. At `MemAvailable` 17.0 → `scope_phys` 5.7, floor 5.0 → launch, with High 4.7 / Max 5.7. At today's 12.5 → `scope_phys` 1.2 → **refuse**.

### 7.2 Rules

1. **Do not load any GGUF** unless the WP is gated and you are the only runner. Header parsing and Q0's range fetch are not loading.
2. **Before a run:**
   - `cohercer serve --dry-run` reports fit and a non-refused scope;
   - the live §7.1 gate holds;
   - GTT used ≤ 0.5 GiB;
   - nothing else is building.
3. **Hold `flock /tmp/inkling-model.lock`** for the whole run. Builds take the same lock.
4. **Launch only through the guard** (WP-M4/W1). Before W1 lands, use by hand:
   `systemd-run --user --scope -p MemoryHigh=<H> -p MemoryMax=<M> -p MemorySwapMax=2G -p OOMPolicy=kill -- sh -c 'echo 1000 > /proc/self/oom_score_adj && exec "$@"' sh llama-server …`, with H and M from §7.1.
5. **Stop the run** if any sample shows `MemAvailable` < 1.0 GiB, GTT > 10.88 GiB, or `memory.events` `oom_kill` > 0. Record it as a failure; do not retry.
6. **Never pass to a MoE or Qwen4 run** (cohercer refuses without `--force`):
   - `--no-mmap`, `--mlock` (stock tree; absent in `inkling:`);
   - `-lm`/`--load-mode` `none|mlock|mmap+mlock|dio`;
   - `-lzm`/`--lazy-mode off`;
   - the same values via `LLAMA_ARG_LOAD_MODE`/`LLAMA_ARG_LAZY_MODE`;
   - `GGML_XDNA_CLAIM_MUL_MAT_ID=1`.
   Always pass `-fit off`.
7. **Never serve:** Inkling Unbound v3.1 Q4_K_M (OOM); Qwen4 Q3_K_M or larger.
8. **Never write to or format the ADATA SSD** except adding model files. It holds personal backups. Probes are read-only.
9. **One model process at a time.** `cohercer stop`, then confirm GTT is back at baseline ± 64 MiB.
10. **Never run `sudo`.**

---

## 8. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| GTT charged to memcg [U] | Scope `MemoryMax` too tight → server OOM at load | Q6 calibration launch; `gtt_charged` switch |
| Desktop holds ~10 GiB (live) | Qwen4 cannot pass the launch gate | Free memory before Q6; gate refuses cleanly |
| `inkling:` pre-#33626 graph drift (`case 48`) | Wrong output | Q6 coherence, Q7 PPL, D6 |
| USB/ntfs3 random reads < 1,000 IOPS | PLE stalls decode | Q6 probe; warn gate; ext4 partition is a user option |
| CPU-moe experts evicted by PLE churn | tg collapses (seconds per token) | `MemoryHigh` floor; `majflt` telemetry; optional fadvise trimmer (M5) |
| op_offload copies whole CPU expert tensors per ubatch | pp slower; full expert fault-in from USB | Q7 `--no-op-offload` A/B |
| D5=0 changes routing for direct MoE users | Ops on CPU instead of HAX CPU | Dispatches were 0 anyway [M]; M1 (c) pins `MUL_MAT` |
| Non-IQ2_M fit is [E] | Stretch quant misfits | Run Q0 on that header first |
| MTP on | +0.5 GiB GTT | Preflight with `load_mtp=True` before Q7's MTP arm |
| Agents building during a model run | Global OOM (2026-12-02 precedent) | §7.2 rule 3 |
| D6 tree update | CMake configure fails on the commit lock | D6 includes editing `CMakeLists.txt:22` |

## 9. Non-goals

- Rust rewrites of the CLI, preflight or backend.
- Any edit to `stock:` or `inkling:` source (tree update = D6).
- A T1 MoE NPU route.
- v2 co-execution for Qwen4 or Inkling.
- Qwen4 vision, video, or > 128k context.
- Expert streaming or prefetch beyond mmap and `--n-cpu-moe`.
- Trimming staging BOs before M2/M3b justify it.

## 10. User decisions

- **D1:** Commit or discard the dirty `scripts/cohercer.py` + `bench/inkling/harness/*` (Inkling filename). Blocks W1.
- **D2:** The SSD is mounted `ntfs3` over `uas` (done). Add a persistent udisks/fstab rule pinning `ntfs3` (not `ntfs-3g`)? Recommended yes, made by the user (the plan never edits system config or runs sudo).
- **D3:** Quant: **IQ2_M** (recommended). IQ3_XXS only if Q6 shows a PLE resident set < 500 MiB. Also accept that Q6 needs about **16.5 GiB live `MemAvailable`** (today about 12.5), which means closing apps or agents during model runs.
- **D4:** `xdna-memguard`: **(a) C++20 in `ggml-xdna/tools/memguard/`, standalone, no ggml/XRT link (recommended; 0 new toolchain bytes on `/`)**; (b) Rust/musl in `tools/memguard/` (about 2 GB on `/`, which has 21 GB free); (c) defer until after M3b/Q6.
- **D5:** C++ default for `GGML_XDNA_CLAIM_MUL_MAT_ID`: **0 (recommended)**, with M1 updating `test_hax_routing.cpp:1605` + `test_api_v3_hardening.cpp:575` to test both default-off and opt-in-on; or 1 (v1.0.3-identical, tests untouched, F1 stays for direct non-cohercer runs; cohercer still sets 0).
- **D6:** If Q6 fails or the output is incoherent: update `inkling:` past #33626, which means editing `GGML_XDNA_ALLOWED_LLAMA_COMMITS` at `ggml-xdna/CMakeLists.txt:22` (or `-DGGML_XDNA_ALLOW_ABI_DRIFT=ON`), rebuilding `build-v3/` and `build-v2-api3/`, and rerunning the API v3 CTests. The alternative is to drop the mode.
- **D7:** Staging stats vs Invariant I6 (`src/xdna-exec.cpp:281`): **(a) gate the fields behind v2-on or `GGML_XDNA_STATS_STAGING=1`, I6 unchanged (recommended)**; or (b) amend I6 so additive `ggml-xdna-stats-v1` keys are always allowed.
- **Roster confirm (not a design decision):** The 2026-11-29 note says "no antigravity". This roster puts Hydrogen on antigravity for Q0, W1 and Group C, as the orchestrator's brief asks. Confirm it, or swap H for DP on Q0/W1 and a single Luna-supervised runner on Group C.

## Sources

- r1: `ggml-xdna/docs/rust_qwen4_plan_r1.md`. Neon review: `ggml-xdna/docs/rust_qwen4_plan_r1_neon_review.md`.
- Web (r1): HF blog Qwen 4; Unsloth Qwen4 guide; `bartowski/Qwen4-35B-A3B-GGUF` incl. `layouts/*.layout.json`; `ggml-org/Qwen4-35B-A3B-GGUF`; `Qwen/Qwen4-35B-A3B` config.json.
- Round 3 checks: greps and `sed` of the files cited in §R; `/proc/meminfo`, `/proc/cpuinfo`, `df`, `findmnt`, `cgroup.controllers`, `ulimit -l`, `systemctl --version`; one `python3 -m unittest` run of `test_v2_budget.py`. No GGUF data was loaded and no sudo was used.
