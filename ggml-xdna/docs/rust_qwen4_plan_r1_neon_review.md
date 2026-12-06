# Adversarial Architectural Review — `rust_qwen4_plan_r1.md` (Round 2: Gemini Neon High)

- **Target draft:** `/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/rust_qwen4_plan_r1.md`
- **Branch / host:** `dev/v2-parallel` (`cc77c06`, dirty `scripts/cohercer.py` & `bench/inkling/harness/*`), Linux `7.2.14-arch1-1`, Krackan 1 APU (22.75 GiB unified RAM, live `MemAvailable = 12.0–12.6 GiB`, swap = 11.4 GiB zram + 8 GiB swapfile).
- **Verdict:** **`REVISE`**

r1 gets the three headline strategic calls right: (1) rewriting the CLI/backend in Rust saves negligible memory, (2) **F1** (`MUL_MAT_ID` pinning in ACCEL mode) is the highest-impact C++ memory fix, and (3) `Qwen4-35B-A3B` `IQ2_M` with XDNA off, lazy PLE, and `--n-cpu-moe` is the right target. However, direct source and live-host verification uncovered **8 blocking flaws** across C++ test compatibility, cgroup v2 memory policy, `llama.cpp-inkling` flags/repack/indexer math, test-runner/fixture/file-disjointness contracts, and USB random-I/O gating that will cause immediate failures if executed as written.

---

## 1. Citation Spot-Check Summary

Most `[H]`/`[M]` citations in r1 hold up (`src/ggml-xdna.cpp:246, 993-999, 1089-1097, 1132, 1283-1313`; `src/xdna-buffer.cpp:317-335`; `src/xdna-exec.cpp:258, 734-740, 786-835, 1934-1949, 2112, 2244-2250, 2952`; `src/xdna_common.hpp:45`; `scripts/cohercer.py:186, 1346, 1470-1483, 1489-1560, 1640, 1688-1691, 3031-3101`; `llama.cpp/src/llama-model-loader.cpp:1212-1220, 1551-1566`; `llama.cpp-inkling/src/llama-arch.cpp:49, 1227`; `common/common.h:504, 514`; `common/arg.cpp:2406-2408, 2864-2873`; `src/models/qwen4exp.cpp:81, 216-217`).

Citations that are **inaccurate, incomplete, or contradicted by source/host**:
1. **Existing CTest invariance under WP-M1** — contradicted by `tests/test_hax_routing.cpp:1572-1608` and `tests/test_api_v3_hardening.cpp:566-660` (see B1).
2. **`-lm off` flag** — does not exist in `~/llama.cpp-inkling/common/arg.cpp:2666-2682` (see B3).
3. **`CPU_REPACK` weight types (`repack.cpp:4979-5150`)** — lists ARM NEON-only types (`Q5_K`, `Q6_K`, `Q8_0`, `Q1_0`) as repackable on x86_64 (see B4).
4. **Indexer cache formula (`qwen4exp.cpp:81`)** — uses `ctx/4` instead of full `ctx` (`llama-memory-hybrid-idx.cpp:50-72`, 4× undercount; see B5).
5. **`tests/py/fixtures` Inkling fixture** — does not exist; only `v2_co_rates_*.json` and `v2_stats_*.json` exist in `ggml-xdna/tests/py/fixtures/` (see B6).
6. **`pytest` acceptance commands** — `pytest` is not installed on host; all Python tests use `unittest` (see B6).
7. **MTP `blk.40` placement** — §4.4/§4.5 assume `blk.40` (q4_0 experts) loads onto GPU at `-ngl 99`, whereas `load_mtp` defaults to `false` (`llama-model.cpp:3646, 4219-4221`), so `blk.40` is skipped with `TENSOR_SKIP` unless MTP is enabled (see §4).

---

## 2. Blocking Flaws

### B1. WP-M1 breaks two existing C++ tests while declaring the CTest suite unchanged (and omits `op_offload` & env scrubbing)
- **Evidence:**
  - `ggml-xdna/tests/test_hax_routing.cpp:1572-1608` (`test_mul_mat_id_supports_op_routing`): explicitly unsets `GGML_XDNA_ALLOW_T2` (`:1574`), switches to ACCEL (`:1603`), and asserts:
    `expect(supports(dev, f.dst), "ACCEL accepts plain MUL_MAT_ID at M=32");` (`:1605`).
  - `ggml-xdna/tests/test_api_v3_hardening.cpp:566-660` (`test_device_supports_op_rejections` -> `check_supports_op_mode`): runs ACCEL (`:655-656`) after `EnvRestore` (`:517`) cleared `GGML_XDNA_ALLOW_T2`, and asserts:
    `expect(ggml_backend_dev_supports_op(dev, fx.mmid_q4k_valid), lbl("accepts valid Q4_K MUL_MAT_ID"));` (`:575`).
  - Yet WP-M1 sets default `GGML_XDNA_CLAIM_MUL_MAT_ID=0`, excludes both test files from its exclusive file list (`rust_qwen4_plan_r1.md:312`), and states `"the existing CTest suite is unchanged"` (`:359`). That is impossible if D5=0.
  - Secondary gap in `scripts/cohercer.py:190-198`: `XDNA_ENV_KEYS` does not include `GGML_XDNA_CLAIM_MUL_MAT_ID` or `GGML_XDNA_ALLOW_T2`, so inherited shell values would leak into child processes when XDNA is off.
  - Secondary runtime interaction (`src/ggml-xdna.cpp:1307-1317`, `~/llama.cpp-inkling/ggml/src/ggml-backend.cpp:1401-1408, 1765-1774`, `ggml-vulkan-debug.cpp:821-830`): once XDNA stops claiming `MUL_MAT_ID` (or XDNA is off), CPU-moe `MUL_MAT_ID` nodes have `ggml_vk_get_op_batch_size(op) == op->ne[2]` (`>= 32` during `pp512`). With default `op_offload=on` (`common.h:609`), Vulkan steals those ops (`1.off`). Split reuse (`ggml-backend.cpp:1766`) caps extra GTT at ~1 expert tensor (~90–140 MiB), **but** `ggml_backend_tensor_copy` copies the full `[512, 2048, 256]` tensor for all 12 CPU-moe layers (~3.2 GiB/ubatch memcpy AND faults in all 256 experts from USB on the first prefill!).

### B2. WP-M4 / WP-W1 / §7 cgroup v2 policy (`MemoryMax = preflight RAM + 1 GiB` + `MemorySwapMax=0`) will either thrash/OOM-kill the server or fail to protect the desktop
- **Live host verification:** Unified `cgroup2fs` on Linux `7.2.14-arch1-1`; `user@1000.service` delegates `cpu memory pids` (NOT `dmem`, NOT `io`); `systemd-run --user --scope` works (`SYSTEMD_RUN_OK`); unprivileged `echo 1000 > /proc/self/oom_score_adj` works.
- **Why r1's formula breaks in both interpretations:**
  1. Linux cgroup v2 `memory.current` charges **both anonymous pages AND clean file page cache** faulted inside the scope (3.2 GiB CPU-moe experts + 0.5 GiB `token_embd` + lazy PLE working set up to 10.73 GiB), while **not** charging amdgpu GTT/TTM buffers (`~9.0–10.5 GiB`, since `dmem` is not delegated).
  2. In `scripts/cohercer.py:1638-1642`, `ram_need_bytes` *excludes* `file_backed` (`ram = placed["cpu"] - file_backed + ...`). For Qwen4 IQ2_M (XDNA off, mmap, `-nr`), `ram_need_bytes` is only **0.5 GiB** (`MOE_RAM_MARGIN_BYTES`). Setting `MemoryMax = ram_need_bytes + 1 GiB = 1.5 GiB` would immediately thrash all 3.2 GiB of CPU-moe experts on every layer (reading ~3.2 GiB/token over USB) or OOM-kill `llama-server` during startup.
  3. Conversely, setting `MemoryMax = uma_budget + 1 GiB` (`19.25 GiB`) ignores the ~10.3 GiB of GTT outside memcg, permitting `GTT + memory.current` to reach ~29.5 GiB > 22.75 GiB RAM — defeating desktop OOM protection.
- **Why `MemorySwapMax=0` is harmful here:**
  With live `MemAvailable ≈ 12.6 GiB` (desktop already uses ~2.5 GiB of zram), once ~10 GiB of GTT is allocated outside memcg, physical headroom inside the scope is tight. `MemorySwapMax=0` blocks even small transient anon spikes (compute scratch, thread stacks, Vulkan CPU-side allocations, or repacked weights on other modes) from using fast zram, forcing cgroup reclaim to evict **hot file-backed CPU-moe experts** or invoke the cgroup OOM killer prematurely.
- **Corrected cgroup v2 policy for R2:**
  - Compute the scope's **non-GTT physical cap**:
    `scope_phys = uma_budget - gtt_need_bytes` (capped against `max(live_MemAvailable - 1.0 GiB, min_working_set)` when desktop is heavy; e.g., for Qwen4 IQ2_M with `uma_budget = 18.25 GiB` and `gtt_need ≈ 10.3 GiB`, `scope_phys ≈ 7.95 GiB`).
  - Preflight must require `scope_phys >= anon_need + hot_cpu_file_bytes + 1.0 GiB` (for Qwen4 IQ2_M: `0.5 + 3.7 + 1.0 = 5.2 GiB` minimum so hot experts + `token_embd` stay resident).
  - Set **`MemoryHigh = scope_phys - 1.0 GiB`** (e.g. `~6.9 GiB`): triggers gentle in-scope reclaim of cold PLE page cache *before* pressuring desktop processes while preserving the 3.7 GiB hot expert working set.
  - Set **`MemoryMax = scope_phys`** (e.g. `~7.95 GiB`).
  - Set **`MemorySwapMax = 2G`** (small configurable zram safety valve for cold anon spikes; reserve `MemorySwapMax=0` only for explicit leak-detection / soak tests).
  - Keep `oom_score_adj = 1000` and add `-p OOMPolicy=kill` (or `ManagedOOMSwap`/`MemoryOOMGroup` where supported by transient scopes) so all threads/helpers terminate cleanly on cgroup OOM.

### B3. Nonexistent `-lm off` flag and incomplete `--load-mode` / `--lazy-mode` refusal guard
- **Evidence:** `~/llama.cpp-inkling/common/arg.cpp:2666-2696` and `include/llama.h:208-224`:
  - `-lm` / `--load-mode` accepts **`auto | none | mmap | mlock | mmap+mlock | dio`**. There is **no `-lm off`**.
  - `-lzm` / `--lazy-mode` accepts **`on | auto | off`**.
  - Note also (`llama-model-loader.cpp:1591-1622`): `init_mappings` still mmaps when `lazy.any()` is true, so `-lm none`/`-lm dio` leaves PLE lazy **but** disables mmap for the 3.7 GiB CPU-moe experts + `token_embd`, converting them into anonymous RAM; `-lm mlock`/`-lm mmap+mlock`/`--mlock` pins them into unevictable RAM.
- **Impact:** §4.7 (`:295`), WP-W1 (`:443`), and §7 Rule 6 (`:535`) check for `-lm off`, leaving `-lm none`, `-lm mlock`, `-lm mmap+mlock`, `-lm dio`, and `-lzm off` / `--lazy-mode off` unguarded.

### B4. `CPU_REPACK` type list in F3 and WP-Q1 is wrong for x86_64 (Krackan 1 / Zen 5)
- **Evidence:** `~/llama.cpp-inkling/ggml/src/ggml-cpu/repack.cpp:4979-5155`:
  - **Repacked on x86_64 (Zen 5 AVX2 + AVX-512):** `Q4_0` (`:4980`, AVX2), `Q4_K` (`:5021`, AVX2), `Q2_K` (`:5048`, AVX-512), `IQ4_NL` (`:5087`, AVX2), `MXFP4` (`:5109`, AVX2).
  - **NOT repacked on x86_64 (ARM NEON / RISC-V only):** `Q5_K` (`:5064-5074`), `Q6_K` (`:5075-5085`), `Q8_0` (`:5119-5149`), `Q1_0` (`:5150-5155`).
- **Impact:** Hardcoding all 9 types in WP-Q1 misclassifies CPU `Q5_K`, `Q6_K`, and `Q8_0` tensors (e.g., Inkling experts/dense or Qwen4 shared/output CPU fallback) as `cpu_repack_anon` instead of `cpu_file`, inflating estimated anon RAM and distorting `--n-cpu-moe` selection.

### B5. Indexer cache formula is 4× too low (`ctx/4` vs `ctx`), and `_GGUF_PER_LAYER_SUFFIXES` misses recurrent/compress arrays for >64-layer models
- **Evidence:**
  - `~/llama.cpp-inkling/src/llama-memory-hybrid-idx.cpp:50-72` & `src/models/qwen4exp.cpp:81, 466, 833-835`: the indexer KV cache allocates `kv_size = cparams.n_ctx_seq` (full `ctx`, **not** `ctx/4`), 1 head, `n_embd_head_k_full = indexer_head_size * indexer_kpool_row = 128 * 2 = 256`, using `params.type_k` (`q8_0` = 1.0625 B/elem, supported on Vulkan per `ggml-vulkan-types.h:697-707`).
  - Exact Qwen4 indexer cache size across 10 QSA layers:
    - `ctx = 32768`, `q8_0`: `10 × 1 × 256 × 1.0625 × 32768 = 89.1 MB = 0.083 GiB` (vs r1's `0.03 GiB`; at `f16` it is `0.156 GiB`; at `ctx = 131072`, `q8_0` it is `0.332 GiB`).
  - Recurrent state verified in `~/llama.cpp-inkling/src/llama-hparams.cpp:208-285` & `src/llama-memory-recurrent.cpp:109-148`: `s` = `30 × 128 × 4096 × 4 B = 60 MiB`, `r` = `30 × 3 × (4096 + 2×16×128) × 4 B = 2.81 MiB`, plus `cache_ple_r_l` on layer 1 and `rs_replay` pending buffers (`spk`/`spv`/`spgb`) scaled by `n_rs_seq + 1` when speculative/MTP rollback is enabled.
  - `scripts/cohercer.py:170-174, 1037`: `_GGUF_PER_LAYER_SUFFIXES` only exempts 3 suffixes from the 64-element array truncation limit. Qwen4's 41 blocks sneak under 64, but 65+-block hybrids would silently lose `.attention.recurrent_layers` and `.attention.compress_ratios`.

### B6. Test runner (`pytest` absent), missing Inkling fixture, WP-M1/M2 file & I6 conflict, and 4-build-dir ambiguity
- **`pytest` is not installed** (`which pytest` returns nothing). All 7 existing test files under `ggml-xdna/tests/py/` use stdlib `unittest` (`python3 -m unittest`). WP-M3 (`:383`), WP-M4 (`:397`), and WP-Q2 (`:437`) require `pytest` in Accept.
- **Missing Inkling fixture:** WP-Q1 (`:422`) references `"the existing Inkling fixture in tests/py/fixtures"`. Only `v2_co_rates_*.json` and `v2_stats_*.json` exist there; `test_moe_preflight.py:76-112` uses in-memory synthetic `_write_gguf()` builders.
- **WP-M1 vs WP-M2 file collision + I6 stats schema contradiction:**
  - WP-M2's table (`:313`) claims `src/xdna-exec.cpp only`, yet its Accept (`:370`) adds a C++ test under `tests/` — which requires editing `tests/CMakeLists.txt` (exclusively owned by WP-M1) or an existing test file (owned by WP-M1 if D5=0). Fix: place new C++ tests in `tests/v2/test_*.cpp`, which `tests/v2/CMakeLists.txt:7` auto-discovers via `file(GLOB ...)` with zero `CMakeLists.txt` edits.
  - `src/xdna-exec.cpp:281` enforces r2 Invariant I6 (`// v1.0.3 byte-identical output unless co-execution was enabled (I6)`). Adding `staging_bytes_now`/`staging_bytes_peak` unconditionally contradicts that contract unless R2 explicitly amends I6 for additive `ggml-xdna-stats-v1` keys (or gates them).
- **Build directory & commit-lock drift:**
  - `ggml-xdna/` currently has **four** build dirs: `build/` (API v2), `build-v3/` (API v3), `build-v2-api2/` (API v2), `build-v2-api3/` (API v3). `scripts/cohercer.py:324, 334` uses `build/` and `build-v3/`, while v2 tests also use `build-v2-api2/` and `build-v2-api3/`. R2 must name the exact build dirs M1/M2 must update and test.
  - `ggml-xdna/CMakeLists.txt:22` enforces `GGML_XDNA_ALLOWED_LLAMA_COMMITS "ece963f41b0b" "115deee8"`. Triggering D6 (updating `~/llama.cpp-inkling` past #33626) will fail CMake configure unless line 22 is updated or `-DGGML_XDNA_ALLOW_ABI_DRIFT=ON` is passed.

### B7. WP-Q6/Q7 lack a 4K random-read USB SSD gate, page-fault telemetry, and `--no-op-offload` A/B
- **Evidence (live sysfs + source):**
  - `/dev/sda` (`ADATA SC610`) runs over `/sys/bus/usb/drivers/uas` (UASP — good!) with `queue/nr_requests = 60`, `rotational = 1`, **`read_ahead_kb = 1024`** (1 MiB).
  - `qwen4exp.cpp:116, 1341-1361` + `llama-impl.cpp:22-41` + `llama-mmap.cpp:745`: each token hashes **16 random 72-byte rows** (`(3-1)*8`) across 10.73 GiB with `POSIX_MADV_RANDOM` (preventing 1 MiB readahead) and batched `llama_prefetch_rows`. That is **16 random 4 KiB reads (64 KiB)/token** on decode, and **8,192 random 4 KiB reads (32 MiB)** on `pp512`.
  - Sequential 1 GiB `dd iflag=direct` (F7) does not measure 4K random-read IOPS/latency on `ntfs3`/USB! And if the 3.2 GiB CPU-moe experts (which do *not* get `POSIX_MADV_RANDOM`) are ever evicted, `read_ahead_kb = 1024` causes ~3× read amplification (~96 MiB raw -> ~288 MiB/token from USB = unusable `<1 t/s`).
  - WP-M3 / WP-Q6 do not capture `majflt`/`minflt` from `/proc/<pid>/stat` (fields 10 & 12), which is the direct signal distinguishing PLE random-I/O stalls from CPU-moe expert thrashing.

### B8. WP-W1 file list & dry-run contract miss `test_inkling_tuning.py` and contradict `-fit off`
- **Evidence:** WP-W1 (`:326`) lists `scripts/cohercer.py`, `tests/py/test_cohercer_cli.py`, `tests/py/test_moe_preflight.py`, `README.md`, omitting `tests/py/test_inkling_tuning.py` (which checks Inkling's `argv`, `XDNA_ENV_KEYS`, and preset flags).
- WP-W1 (`:443`) adds `-fit off` to all MoE modes and `GGML_XDNA_CLAIM_MUL_MAT_ID=0` to MoE XDNA modes, while (`:451`) simultaneously asserts `"the existing 27B/9B/Inkling dry-run argv is unchanged except for the guard prefix"`. Those two lines contradict each other for Inkling.

---

## 3. Concrete Amendments Required for R2

1. **WP-M1:**
   - If D5=0 (recommended): add `tests/test_hax_routing.cpp` and `tests/test_api_v3_hardening.cpp` to WP-M1's file list, updating lines `:1605` and `:575` to assert rejection when `GGML_XDNA_CLAIM_MUL_MAT_ID` is unset and acceptance when `=1` or `GGML_XDNA_ALLOW_T2=1`.
   - Put the new unit test in `tests/v2/test_moe_claim.cpp` (auto-globbed by `tests/v2/CMakeLists.txt:7`) so no `CMakeLists.txt` edit is needed.
   - Build & run CTest in `build/` and `build-v3/` (and `build-v2-api2/` + `build-v2-api3/` if retained on branch).
2. **WP-M2:**
   - Put the new no-XRT stats test in `tests/v2/test_staging_stats.cpp` (zero file overlap with M1).
   - Explicitly document in R2 (and update the comment at `src/xdna-exec.cpp:281`) that `staging_bytes_now`/`staging_bytes_peak` are additive fields in `ggml-xdna-stats-v1` (verified against `test_profiles_and_eval.py` and `test_v2_split_table.py`).
3. **WP-M3:**
   - Add `/proc/PID/stat` `minflt`/`majflt` and `/proc/PID/io` `read_bytes` to the census sampler so Q6/Q7 can quantify USB SSD page faults directly.
   - Change Accept from `pytest` to `python3 -m unittest discover -s tests/py -p 'test_mem_census.py'`.
4. **WP-M4:**
   - Replace the broken `MemoryMax = ram_need + 1 GiB` + `MemorySwapMax=0` rule with the non-GTT physical scope formula from B2 (`MemoryHigh = scope_phys - 1 GiB`, `MemoryMax = scope_phys`, `MemorySwapMax = 2G` default / configurable, `oom_score_adj = 1000`, `OOMPolicy=kill`).
   - Change Accept from `pytest` to `python3 -m unittest`.
5. **WP-Q1:**
   - Parameterize `repack_types` by host ISA, defaulting on x86_64 Zen 5 to `frozenset({"q4_0", "q4_k", "q2_k", "iq4_nl", "mxfp4"})` (matching `repack.cpp:4979-5155`).
   - Replace the nonexistent `"existing Inkling fixture in tests/py/fixtures"` with a synthetic Inkling helper (matching `test_moe_preflight.py:89-112`) or commit an explicit Inkling header fixture.
   - Ensure `blk.{n_layer}` (MTP) is excluded by default (`load_mtp=False`), matching `llama-model.cpp:3646, 4219-4221`.
6. **WP-Q2:**
   - Fix the Qwen4 indexer cache formula to use full `ctx` (`10 × 1 × 256 × KV_BPE[kv_type] × ctx` = **0.083 GiB** at 32k `q8_0`, cited to `llama-memory-hybrid-idx.cpp:50-72`), and include `ple_conv_state` + `rs_replay` pending factor (`llama-hparams.cpp:208-285`, `llama-memory-recurrent.cpp:109-148`).
   - Change Accept from `pytest` to `python3 -m unittest`.
7. **WP-W1:**
   - Add `tests/py/test_inkling_tuning.py` to W1's owned files.
   - Add `GGML_XDNA_CLAIM_MUL_MAT_ID` and `GGML_XDNA_ALLOW_T2` to `XDNA_ENV_KEYS` (`cohercer.py:190-198`), and add `.attention.recurrent_layers` and `.attention.compress_ratios` to `_GGUF_PER_LAYER_SUFFIXES` (`cohercer.py:170-174`).
   - Fix the flag guard to refuse `--no-mmap`, `--mlock`, `-lzm off`/`--lazy-mode off`, and `-lm`/`--load-mode` in `{none, mlock, mmap+mlock, dio}` without `--force` (drop nonexistent `-lm off`).
   - Fix the dry-run contract wording: 27B/9B unchanged except guard prefix; Inkling gains guard prefix + `-fit off` + `GGML_XDNA_CLAIM_MUL_MAT_ID=0`.
   - Enforce preflight check `scope_phys >= anon_need + hot_cpu_file_bytes + 1.0 GiB` before launching MoE presets.
8. **WP-Q6 / WP-Q7:**
   - Before first Qwen4 load in Q6, verify `findmnt` reports `ntfs3` (not `ntfs-3g`), verify `uas` driver, and run BOTH sequential `dd` AND a 4K random-read `pread` probe (QD=1 and QD=16, 4096 reads) on the GGUF. Record pass/warn gate: if QD=16 4K random read is `< 1,000 IOPS` (>16 ms/token PLE floor), flag USB latency immediately.
   - Record `majflt` delta and `read_bytes` during pp512 and tg128 in Q6/Q7.
   - In Q7, add a `--no-op-offload` A/B arm against default `op_offload=on` (testing whether skipping Vulkan's 3.2 GiB/ubatch CPU-moe copy speeds up pp512 and avoids faulting unused experts), and account for +~0.5 GiB GTT when enabling `--spec-type draft-mtp` (`load_mtp=true` activates `blk.40`).

---

## 4. Rust Scope Verdict

**Opus's core conclusion is right, with one important correction on WP-M5:**
- **Correctly rejected:** Rust rewrite of `cohercer.py` (~32–36 MiB foreground / 0 MiB daemon RSS), preflight math, or `ggml-xdna` (zero weight/BO savings, high XRT FFI cost), and in-process llama.cpp governors (forbidden by unmodified-tree rule).
- **Evaluated extra candidate — out-of-process Rust mmap/readahead/reclaim helper for USB SSD PLE/experts:**
  - *Readahead/prefetch:* **Not useful.** An external process cannot predict n-gram hashes ahead of `llama-server`, and `qwen4exp.cpp:1360` already batches all 16 row prefetches via `llama_prefetch_rows` (`llama-impl.cpp:22-41`).
  - *Cold PLE page-cache trimmer (`posix_fadvise(POSIX_FADV_DONTNEED)` on the PLE file range):* Potentially useful **only** if Q6/Q7 proves PLE page-cache growth evicts the 3.2 GiB CPU-moe experts despite `MemoryHigh`. That is a ~20-line call (`os.posix_fadvise` in Python or inside `xdna-memguard`), not a reason to adopt Rust up front.
- **Critique of WP-M5 (`xdna-memguard` in Rust):**
  - The watchdog itself is **genuinely valuable** (more so than r1 emphasizes) because `user@1000.service` does not delegate the `dmem` controller, leaving amdgpu GTT (`9–10.5 GiB`) completely outside `systemd-run --user` `memory.max`.
  - **However**, installing `rustup` + `rustc` + `cargo` + `musl` target + build artifacts consumes **~1.5–2.5 GB on `/`**, which only has **21 GB free** (F7), solely for a ~200-line `/proc`+`/sys` poller. This repository already has a zero-overhead C++20 CMake toolchain (`ggml-xdna/tools/`) that produces an identical `<2 MiB` binary / `<4 MiB` `mlockall` RSS watchdog with **0 bytes of new toolchain on `/`**. Make C++20 the recommended implementation path in D4 unless the user specifically wants Rust installed for broader future tooling.

---

## 5. Qwen4 Fit, Vulkan Op Support & USB Performance Verdict

- **`qwen4exp.cpp` & Vulkan op verification (resolving r1 `[U]`s):**
  - Static inspection of `~/llama.cpp-inkling` (`115deee8`, `b12840`) confirms **all Qwen4-specific ops are supported by Vulkan at Qwen4-35B-A3B shapes**:
    - `GGML_OP_LIGHTNING_INDEXER` (`ggml-vulkan.cpp:17268-17301`, `ggml-vulkan-types.h:697-707`): `head_dim == 128` and **`GGML_TYPE_Q8_0` K-cache supported**.
    - `GGML_OP_DSV4_HC_PRE` / `GGML_OP_DSV4_HC_POST` (`ggml-vulkan.cpp:17186-17210`): `hc == 4`, `F32` supported.
    - `GGML_OP_TOP_K_MASK` (`:17302-17325`) and `GGML_OP_GATED_DELTA_NET` (`:17326-17338`, `S_v == 128`): supported.
    - `GGML_OP_MUL_MAT_ID` for `IQ2_S`/`IQ3_S`/`IQ4_XS` (`:1720-1731`): supported (note `IQ2_S` uses the non-MMQ shader; `IQ3_S`/`IQ4_XS` have MMQ paths).
  - Pre-#33626 drift risk is real: `qwen4exp.cpp:168-171` still switches on `case 48: type = LLM_TYPE_A3B` (a 48-layer draft vs release 40 trunk layers), confirming Q6 coherence + Q7 PPL + D6 are necessary.
- **Fit math verdict (`IQ2_M` vs `IQ3_XXS`):**
  - **`IQ2_M` fits cleanly** — even slightly *better* than r1 calculated for non-MTP runs because `load_mtp=false` skips `blk.40` (`~0.5 GiB`), bringing active non-PLE weights to ~12.5 GiB (~9.0 GiB GTT + ~3.5–3.7 GiB file-backed CPU-moe + `token_embd`), leaving **~4.2–4.5 GiB** inside the 18.25 GiB UMA cap for KV (0.33) + GDN (0.063) + indexer (0.083) + compute (~0.8–1.0) + ~2.7–3.0 GiB of PLE working-set cache.
  - **`IQ3_XXS` is high thrash risk**: ~15.25 GiB non-PLE leaves `<0.5–0.8 GiB` for PLE page cache after corrected KV/GDN/indexer/compute, risking continuous eviction of the ~5.7 GiB CPU-moe experts over USB. Keep `IQ2_M` primary; gate `IQ3_XXS` strictly behind Q6 measuring `<500 MiB` PLE resident working set.
- **USB SSD decode usability math:**
  - Confirmed `uas` driver (`nr_requests=60`) + `ntfs3` + `POSIX_MADV_RANDOM` + `llama_prefetch_rows`.
  - **PLE on decode:** 16 random 4 KiB reads/token. On a healthy UASP SSD (3,000–10,000 IOPS at QD=16), that is **1.6–5 ms/token** (usable; <15% of ~40 ms CPU-moe compute). If NTFS/USB bridge degrades to <1,000 IOPS, PLE alone costs >16 ms/token and `pp512` (8,192 random reads) stalls >8 s.
  - **CPU-moe expert eviction:** Catastrophic (~96 MiB/token raw, ~288 MiB/token amplified by `read_ahead_kb=1024` -> **0.7–14 s/token**). Preventing expert eviction via the corrected `MemoryHigh` / `scope_phys` floor (B2) is mandatory.
- **NPU eligibility (§4.6):** **Definitively confirmed: XDNA off.** Zero NPU benefit (`MUL_MAT_ID` has no T1 kernel, unsupported `iq2_s`/`iq3_s` types, 16 rows/expert < 32 min_batch; shared/output are `q8_0`; dense blocks live on `Vulkan0` at `-ngl 99`).

---

## 6. Proposed WP -> Agent Execution Roster Mapping

| Phase | WP | Builder | Reviewer(s) | Notes / Serialization |
|---|---|---|---|---|
| **Prep** | D1–D6 resolution | User + **Hydrogen** (`antigravity`) | — | Commit/discard dirty files before Group B; confirm D3/D4/D5 |
| **Group A** (parallel, no model) | **WP-M1** (`MUL_MAT_ID` gate + C++ tests) | **DeepSeek Pro** (`deepseek/deepseek-v4-pro` on OpenCode) | **Luna 6 Reviewer A** (`codex` #1) | Build/CTest `build/` & `build-v3/` serially with M2 |
| **Group A** | **WP-M2** (staging BO accounting + `tests/v2/test_staging_stats.cpp`) | **DeepSeek Pro** (`deepseek/deepseek-v4-pro` on OpenCode) | **Luna 6 Reviewer A** (`codex` #1) | Disjoint from M1 once test is in `tests/v2/` |
| **Group A** | **WP-Q1** (`scripts/moe_place.py`) | **DeepSeek Pro** (`deepseek/deepseek-v4-pro` on OpenCode) | **Luna 6 Reviewer B** (`codex` #2) | Wait for Q0 fixture or hand-crafted header dict |
| **Group A** | **WP-Q2** (`scripts/hybrid_kv.py`) | **DeepSeek Pro** (`deepseek/deepseek-v4-pro` on OpenCode) | **Luna 6 Reviewer B** (`codex` #2) | Verify formulas against `llama-memory-hybrid-idx.cpp` & `llama-hparams.cpp` |
| **Group A** | **WP-Q0** (`scripts/gguf_remote_header.py` + IQ2_M fixture) | **DeepSeek Flash** (`deepseek/deepseek-v4.1-flash` on CommandCode) | **Luna 6 Reviewer B** (`codex` #2) | Run first in Group A so Q1/Q2 use real fixture |
| **Group A** | **WP-M3** (`scripts/mem_census.py` + `minflt`/`majflt`) | **DeepSeek Flash** (`deepseek/deepseek-v4.1-flash` on CommandCode) | **Luna 6 Reviewer B** (`codex` #2) | Stdlib `unittest` only |
| **Group A** | **WP-M4** (`scripts/launch_guard.py`, fixed cgroup v2 math) | **DeepSeek Flash** (`deepseek/deepseek-v4.1-flash` on CommandCode) | **Luna 6 Reviewer A** (`codex` #1) | Zero subprocesses in tests |
| **Group B** (single owner) | **WP-W1** (`cohercer.py` + `qwen4-35b` + all CLI/MoE/Inkling tests) | **Hydrogen** (`antigravity`) | **Luna 6 Reviewers A & B** (`codex` pair) | After D1 + Group A sign-offs |
| **Group C** (strictly serial, `flock`) | **WP-M3b, Q5, Q6, Q7** (census, download, 4K SSD probe, load, bench) | **Hydrogen** (`antigravity`) | **Luna 6 Reviewer A** (safety/logs) | One model process at a time; never overlap builds |
| **Optional** | **WP-M5** (`xdna-memguard` C++20 or Rust per D4) | **DeepSeek Pro** (C++20/Rust) | **Luna 6 Reviewer A** (`codex` #1) | After M4 & D4 |
| **Continuous** | Session notes, §1.2 `[M]` ledger, Q5/Q6/Q7 benchmark tables | **Luna 6 Notes** (`codex` / ChatGPT) | — | Read-only on code; writes exclusively to `docs/notes/` |

---

## 7. Adjustments to §9 User Decisions

- **D1:** Unchanged (commit or discard dirty `cohercer.py` & `bench/inkling/harness/*`; blocks W1).
- **D2:** Unchanged (note `/dev/sda` is confirmed on `uas` + `ntfs3`; decide on persistent udev/fstab `ntfs3` rule).
- **D3:** Keep `IQ2_M` strongly recommended; explicitly warn that `IQ3_XXS` risks USB expert thrashing unless Q6 proves PLE resident working set `< 500 MiB`.
- **D4 (REVISE to 3-way):** Because `/` has only 21 GB free and `dmem` is not delegated (making a GTT-aware watchdog genuinely useful), choose: **(a) C++20 `xdna-memguard` in `ggml-xdna/tools/` (Recommended — 0 new toolchain bytes on `/`, same `<4 MiB` `mlockall` RSS)**, (b) install Rust/musl (~2 GB on `/`) for `tools/memguard/`, or (c) defer until after M3b/Q6.
- **D5 (CLARIFY):** Default `0` (Recommended, memory-safe) requires updating 2 assertions in `tests/test_hax_routing.cpp:1605` and `tests/test_api_v3_hardening.cpp:575` to test both default-off and opt-in-on; default `1` leaves existing CTests untouched but keeps F1 active for direct non-cohercer MoE runs.
- **D6 (AMEND):** Note that updating `~/llama.cpp-inkling` past #33626 also requires updating `GGML_XDNA_ALLOWED_LLAMA_COMMITS` in `ggml-xdna/CMakeLists.txt:22` (or passing `-DGGML_XDNA_ALLOW_ABI_DRIFT=ON`), plus rebuilding `build-v3` (and `build-v2-api3`) and rerunning API v3 CTests.
- **D7 (NEW, minor):** Approve relaxing r2 Invariant I6 (`src/xdna-exec.cpp:281`) to permit additive `staging_bytes_now`/`staging_bytes_peak` fields in `ggml-xdna-stats-v1` when `v2_coexec=off`, or gate them behind an env flag.
