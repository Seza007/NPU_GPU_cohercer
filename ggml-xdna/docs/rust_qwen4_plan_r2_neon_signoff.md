# Round 4 Final Sign-Off Review — `rust_qwen4_plan_r2.md` (Gemini Neon High)

- **Target plan:** `/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/rust_qwen4_plan_r2.md`
- **Prior review:** `/home/eternal_whisker/development/NPU_GPU_cohercer/ggml-xdna/docs/rust_qwen4_plan_r1_neon_review.md`
- **Branch / workspace:** `dev/v2-parallel`, `/home/eternal_whisker/development/NPU_GPU_cohercer`
- **Verdict:** **`APPROVED_WITH_MINOR_NOTES`**

All 8 blocking flaws (**B1–B8**) from Round 2 are cleanly resolved in `rust_qwen4_plan_r2.md`. Group A/B/C work packages are strictly file-disjoint, the four C++ build dirs and `unittest` runner contract are accurate, and the execution roster cleanly separates builders, reviewers, and build/run locks. No execution-breaking flaws remain; three small micro-fixes below can be folded directly into WP execution briefs without another planning round.

---

## 1. Resolution of the 4 Round 4 Checks

### (i) B3 Dispute — `--no-mmap` / `--mmap` / `--mlock` vs `-lm` / `LLAMA_ARG_LOAD_MODE`
- **Verdict:** **Opus's dispute and new env-bypass catch are both confirmed.**
- **Source evidence:**
  - `~/llama.cpp-inkling/common/arg.cpp:2666-2683`: `-lm` / `--load-mode` accepts `auto | none | mmap | mlock | mmap+mlock | dio` (no `off`) and binds `.set_env("LLAMA_ARG_LOAD_MODE")` at `:2683`.
  - `~/llama.cpp-inkling/common/arg.cpp:2685-2696`: `-lzm` / `--lazy-mode` accepts `on | auto | off` and binds `.set_env("LLAMA_ARG_LAZY_MODE")` at `:2696`.
  - Grep of `~/llama.cpp-inkling/common/arg.cpp` confirms `--mlock`, `--mmap`, `--no-mmap`, `-dio`, `--direct-io`, `LLAMA_ARG_MLOCK`, `LLAMA_ARG_MMAP`, and `LLAMA_ARG_DIO` **do not exist** in the `inkling:` (API v3) tree.
  - `~/llama.cpp/common/arg.cpp:2639-2663`: `--mlock` (`:2639`, `LLAMA_ARG_MLOCK` at `:2645`), `--mmap`/`--no-mmap` (`:2647-2648`, `LLAMA_ARG_MMAP` at `:2654`), and `-dio`/`--direct-io`/`-ndio`/`--no-direct-io` (`:2656-2657`, `LLAMA_ARG_DIO` at `:2663`) exist as deprecated shims only in `stock:` (API v2), alongside `-lm`/`--load-mode` (`:2665-2682`, `LLAMA_ARG_LOAD_MODE`).
- **Conclusion:** Keeping `--no-mmap` and `--mlock` in cohercer's guard alongside `-lm none|mlock|mmap+mlock|dio`, `-lzm off`, and `LLAMA_ARG_LOAD_MODE`/`LLAMA_ARG_LAZY_MODE` (plus explicit `-lm mmap -lzm on` on argv in the Qwen4 preset) is complete for `inkling:` and defensive across both trees. (Optional stock-tree hardening noted in Micro-Fix #3.)

### (ii) Indexer V-Cache Check (`+0.042 GiB`?)
- **Verdict:** **Definitively K-only — zero V cache is allocated (`+0 GiB`, `[U]` closed as `[H]`).**
- **Source evidence:**
  - `~/llama.cpp-inkling/src/llama-memory-hybrid-idx.cpp:62-64`:
    ```cpp
    // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
    hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
    hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;
    ```
  - `~/llama.cpp-inkling/src/llama-hparams.cpp:313-317`: `is_mla()` asserts that `n_embd_head_k_mla_impl` and `n_embd_head_v_mla_impl` are either both 0 or both non-zero, and returns `n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0` (so setting both to `128` is strictly to pass the assert and make `is_mla() == true`).
  - `~/llama.cpp-inkling/src/llama-kv-cache.cpp:163, 230-235`: `const bool is_mla = hparams.is_mla();` → `const bool has_v = !is_mla;` → `ggml_tensor * v = has_v ? ... : nullptr;`. Passing `type_v` at `llama-memory-hybrid-idx.cpp:69` only populates the constructor signature and log format (`llama-kv-cache.cpp:290`, where `size_v_bytes() == 0`).
  - `~/llama.cpp-inkling/src/models/qwen4exp.cpp:81` + `llama-memory-hybrid-idx.cpp:53,56`: 1 head, `n_embd_head_k_full = 128 * 2 = 256`, `kv_size = cparams.n_ctx_seq`.
- **Conclusion:** Qwen4 indexer cache is **exact K-only = `10 × 1 × 256 × 1.0625 × 32768 = 89.1 MB = 0.083 GiB`** at 32k `q8_0` (`0.332 GiB` at 128k, `0.156 GiB` at 32k `f16`). WP-Q2 can hard-cite these lines and drop the `+0.042 GiB` `[U]`.

### (iii) Kernel 7.2 `amdgpu` GTT vs Memory Cgroup Charging
- **Verdict:** **Sound design, with one 1-line micro-fix required for `MemoryHigh` when `gtt_charged=True`.**
- Opus's correction to R2 is valid: non-delegation of `dmem` does not by itself settle whether TTM system pages are charged to memcg on Linux `7.2.14-arch1-1`. Keeping it `[U]`, exposing `gtt_charged` in WP-M4, and settling it empirically via Q6 step 3's `--guard-calibrate` launch (`MemoryHigh=infinity`, `MemoryMax=uma_budget`, comparing `memory.current` vs `mem_info_gtt_used` at `-c 4096`) cleanly covers both cases with zero model loads during planning.
- **Micro-Fix #1 (important when `gtt_charged=True`):** In `rust_qwen4_plan_r2.md:351` and `:530-531`, `MemoryMax` adds `+ gtt_need` when `gtt_charged=True`, **but `MemoryHigh` stays `scope_phys - margin`**. If `gtt_charged=True`, `memory.current` includes `gtt_need` (`~10.3 GiB`), so an unadjusted `MemoryHigh` (`~6.95 GiB`) would lie *below* GTT alone and continuously throttle/evict all hot CPU-moe experts. Both `MemoryHigh` and `MemoryMax` must shift by `+ gtt_need` when `gtt_charged=True`:
  - `MemoryHigh = scope_phys - margin + (gtt_need if gtt_charged else 0)`
  - `MemoryMax  = scope_phys          + (gtt_need if gtt_charged else 0)`

### (iv) Live-Memory Shortfall (`16.5 GiB` Needed vs `12.5 GiB` `MemAvailable`) & Group A Decoupling
- **Verdict:** **Verified exact; Group A (and Group B) are 100% decoupled and ready to start now.**
- **Math check (`rust_qwen4_plan_r2.md:348-350, 523-537`):**
  - `scope_phys = min(uma_budget - gtt_need, MemAvailable_live - gtt_need - margin)` properly replaces my R2 `max(..., min_working_set)` typo so the live cap binds.
  - Qwen4 IQ2_M: `gtt_need ≈ 10.3`, `anon_need = 0.5`, `hot_cpu_file = 3.5`, `margin = 1.0` → `floor = 5.0 GiB`.
  - Test vectors verified exact: `MemAvailable=20.0 → scope_phys=7.95 (High 6.95 / Max 7.95)`; `MemAvailable=17.0 → scope_phys=5.7 (High 4.7 / Max 5.7)`; `MemAvailable=12.5 → scope_phys=1.2 < 5.0 → Refusal (shortfall 3.8 GiB)`. Live threshold is `10.3 + 5.0 + 1.0 = 16.3 GiB` (`≈ 16.5 GiB` with rounding).
- **Group A decoupling:** All 7 Group A WPs (`Q0, M1, M2, M3, M4, Q1, Q2`) — plus Group B (`W1`, which mocks `MemAvailable` and uses Q0's JSON header fixture) — load **zero** GGUF tensor data (`Q0` fetches only a 32 MiB HTTP Range header; C++ tests cap `VmPeak ≤ 250 MiB`; Python unit tests run offline under `unittest`). They can execute immediately regardless of the current `~12.5 GiB` `MemAvailable`. Only Group C (`M3b, Q6, Q7`) requires freeing ~4 GiB before model launch.

---

## 2. B1–B8, Citation & WP Disjointness Audit

| Item | Status | Verification Summary |
|---|---|---|
| **B1** (`MUL_MAT_ID` claim + tests + `XDNA_ENV_KEYS` + `op_offload`) | **PASS (with Micro-Fix #2)** | `tests/test_hax_routing.cpp:1605` and `tests/test_api_v3_hardening.cpp:575` verified exact (Opus's `:517` citation correction is accurate: `:517` belongs to `test_exec_engine_claim_checks` and restores env on scope exit). **Micro-Fix #2:** `tests/test_hax_routing.cpp:2693-2694` (`test_mul_mat_id_scales_dtypes_zero_and_modes`) has a **second** ACCEL `MUL_MAT_ID` accept assertion under `EnvScope no_t2` (same file, already owned by M1). `tests/v2/test_v2_match.cpp:214` only checks `MUL_MAT_ID` is never grouped (unaffected). `XDNA_ENV_KEYS` additions and Q7 `--no-op-offload` A/B cleanly integrated. |
| **B2** (cgroup v2 policy & GTT charging) | **PASS (with Micro-Fix #1)** | Non-GTT physical cap, `MemoryHigh`/`MemoryMax`/`MemorySwapMax=2G`, `OOMPolicy=kill`, `oom_score_adj=1000`, live gate, and Q6 calibration all cleanly integrated. Apply Micro-Fix #1 (`MemoryHigh + gtt_need` when `gtt_charged=True`). |
| **B3** (load-mode/lazy-mode flags & env) | **PASS** | Resolved per Check (i) above; `-lm off` removed; `LLAMA_ARG_LOAD_MODE`/`LLAMA_ARG_LAZY_MODE` env guard added; preset pins `-lm mmap -lzm on`. |
| **B4** (`CPU_REPACK` x86_64 types) | **PASS** | Parameterized `host_repack_types()` with x86_64 `{q4_0, q4_k, iq4_nl, mxfp4}` (+ `q2_k` on `avx512f`), excluding NEON-only `q5_k/q6_k/q8_0/q1_0`. |
| **B5** (indexer/GDN/MTP/per-layer suffixes) | **PASS** | Full-`ctx` indexer formula (`0.083 GiB`), `n_seq_max` scaling + `parallel=1`, `ple_conv_state`/`rs_replay`, `load_mtp=False` default, Vulkan supports_op `[H]`, and `_GGUF_PER_LAYER_SUFFIXES` additions all integrated. Indexer V `[U]` now closed as K-only (`+0 GiB`). |
| **B6** (`unittest`, fixtures, `tests/v2`, I6, 4 build dirs, commit lock) | **PASS** | Verified `tests/v2/CMakeLists.txt:7` globs `test_*.cpp` and root `CMakeLists.txt:315` calls `add_subdirectory(tests/v2)`, so `tests/v2/test_moe_claim.cpp` (M1) and `tests/v2/test_staging_stats.cpp` (M2) auto-build in all 4 existing build dirs (`build/`, `build-v3/`, `build-v2-api2/`, `build-v2-api3/`) with zero `CMakeLists.txt` edits. `src/xdna-exec.cpp:281` I6 preserved via D7(a) gating. Synthetic Inkling helper + `python3 -m unittest` everywhere. |
| **B7** (USB SSD 4K random-read probe & fault telemetry) | **PASS** | Q6 read-only 4K `pread` probe (QD=1, QD=16, `< 1,000 IOPS` warn gate, `fadvise`) + M3 `minflt`/`majflt`/`read_bytes` cleanly integrated. |
| **B8** (`test_inkling_tuning.py` & dry-run contract) | **PASS** | `tests/py/test_inkling_tuning.py` verified present and owned exclusively by W1; per-mode dry-run contract (27B/9B vs Inkling vs Qwen4) is internally consistent and mocks `MemAvailable`. |
| **WP Disjointness & Roster** | **PASS** | Zero file overlap across Group A (`M1, M2, M3, M4, Q0, Q1, Q2`), Group B (`W1`), and Group C (`M3b, Q5, Q6, Q7`, optional `M5`). Serialized C++ builds (`DP` owns M1 then M2 under `flock`). Disjoint reviewers (`L1` vs `L2`, both on `W1`). Roster assigns `H` (`antigravity`) per orchestrator brief and properly flags the 2026-11-29 `"no antigravity"` note in §10 for explicit user confirmation. |

---

## 3. Final Micro-Fixes (Fold into WP Briefs — No Re-Plan Needed)

1. **WP-M4 (`scripts/launch_guard.py` & `test_launch_guard.py`):** When `gtt_charged=True`, shift **both** `MemoryHigh` and `MemoryMax` by `+ gtt_need` (`MemoryHigh = scope_phys - margin + gtt_need`, `MemoryMax = scope_phys + gtt_need`) and add a unit test asserting `MemoryHigh == MemoryMax - margin` under `gtt_charged=True`.
2. **WP-M1 (`tests/test_hax_routing.cpp`):** In addition to `:1605` (`test_mul_mat_id_supports_op_routing`), update `:2693-2694` (`test_mul_mat_id_scales_dtypes_zero_and_modes`), which also asserts `supports(dev, f.dst)` in `mode=accel` with `GGML_XDNA_ALLOW_T2` unset.
3. **WP-Q2 & WP-W1 (minor polish):**
   - **Q2:** Mark indexer V-cache as **confirmed K-only (`+0 GiB`)**, citing `llama-memory-hybrid-idx.cpp:62-64`, `llama-hparams.cpp:313-317`, and `llama-kv-cache.cpp:163,231,234`.
   - **W1 (optional stock-tree hardening):** Consider also refusing `-dio`/`--direct-io` and env vars `LLAMA_ARG_MLOCK`, `LLAMA_ARG_MMAP=0`, `LLAMA_ARG_DIO` (`stock:common/arg.cpp:2639-2663`) if any stock-tree MoE preset is later added. (Note also a minor prose nit at `r2:191`: `cohercer.py:3467,3517` already defaults `--parallel` to `1`, only mapping `-np < 0` to `4` at `:2713-2714`; keeping `"parallel": 1` explicitly in the preset remains good practice.)

---

## 4. Verified D1–D7 Decision List (Ready for User Sign-Off)

- **D1:** Commit or discard dirty `scripts/cohercer.py` + `bench/inkling/harness/*` (blocks **W1**; does **not** block Group A).
- **D2:** Persistent user-configured udisks/fstab rule pinning `ntfs3` (over `uas`) for the ADATA SC610 SSD — **Recommended: yes** (user-applied; no `sudo` in plan).
- **D3:** Quant selection — **Recommended: `bartowski/Qwen4-35B-A3B-GGUF` `IQ2_M`**. `IQ3_XXS` gated behind Q6 showing PLE resident set `< 500 MiB`. Acknowledge Group C (`Q6`/`Q7`) needs `~16.5 GiB` live `MemAvailable` (closing ~4 GiB of desktop/agent load before model runs).
- **D4:** `xdna-memguard` watchdog — **Recommended: (a) standalone C++20 in `ggml-xdna/tools/memguard/`** (no `ggml-xdna-objs`/XRT link, 0 new toolchain bytes on `/`, `<4 MiB` RSS); alternatives (b) Rust/musl (~2 GB on `/`), (c) defer until after M3b/Q6.
- **D5:** Default for `GGML_XDNA_CLAIM_MUL_MAT_ID` — **Recommended: `0`** (updates `test_hax_routing.cpp:1605,2693-2694` and `test_api_v3_hardening.cpp:575` to test both default-off and opt-in-on); alternative `1` (leaves existing CTests untouched, F1 stays active outside cohercer).
- **D6:** Fallback trigger if Q6 fails/incoherent — update `~/llama.cpp-inkling` past `#33626`, update `GGML_XDNA_ALLOWED_LLAMA_COMMITS` at `ggml-xdna/CMakeLists.txt:22` (or `-DGGML_XDNA_ALLOW_ABI_DRIFT=ON`), rebuild `build-v3/` + `build-v2-api3/`, rerun API v3 CTests; alternative: drop mode.
- **D7:** Staging BO stats vs Invariant I6 (`src/xdna-exec.cpp:281`) — **Recommended: (a) gate `staging_bytes_now`/`staging_bytes_peak` behind `v2_coexec` on or `GGML_XDNA_STATS_STAGING=1`** (I6 unchanged); alternative (b) amend I6 for additive keys.
- **Roster Confirm:** Confirm Hydrogen (`antigravity` / `gemini-4-hydrogen`) on `Q0`, `W1`, and Group C (superseding the 2026-11-29 `"no antigravity"` note), or swap per §10.
