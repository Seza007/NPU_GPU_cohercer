# ggml-xdna v2 r2: in-wave co-execution (architecture plan, revision 2)

Status: design, revision 2 (2026-11-30). It replaces the build scope of [`v2_parallel_cohercer_plan.md`](v2_parallel_cohercer_plan.md). That file stays unchanged. Its §0 (the v1.1 state, the T1 shape tables and the §0.2 routing decision) still applies.

Review: [`review/Y1-review-v2-parallel.md`](review/Y1-review-v2-parallel.md). Its finding IDs (B1–B6, N1–N12) are cited below.

Baseline: ggml-xdna v1.0.3 (`37a6334`, released to `main`).

Hardware: AMD Krackan 1 APU, with an XDNA2 NPU, a Radeon 860M (RDNA 3.5, UMA) and 8 Zen 5 cores. 22.75 GiB LPDDR5X. GPU cap: 512 MiB VRAM + 11.38 GiB GTT.

## Constraint

Neither llama.cpp tree is modified: `~/llama.cpp` (stock, backend API v2, Qwen modes) and `~/llama.cpp-inkling` (API v3, Inkling mode).

Every v2 mechanism lives in `ggml-xdna` and uses only public `ggml.h` / `ggml-backend.h` calls. Each call must exist with the same signature in both trees.

## Provenance labels

- **[M]**: measured, with the source cited.
- **[H]**: read from source or GGUF headers, with file:line.
- **[E]**: estimate, with the formula.
- **[U]**: unverified. A work package (WP) or gate must settle it before anyone relies on it.

---

## 1. What changed from r1, and why

| r1 item | r2 decision | Reason |
|---|---|---|
| §2.2 micro-batch pipeline | **Cut** | Impossible from inside one `llama_decode` without changing llama.cpp. XDNA `graph_compute` must stay synchronous, because the CPU reads `XDNA_Host` outputs with no sync (Y1 B1). |
| §2.3 Mode 2b zero-copy decode | **Cut** | XDNA never sees M=1 nodes in ACCEL mode. Claiming them adds a submit per wave per token (Y1 N6). |
| §2.3 MTP/spec front end in ggml-xdna | **Cut**: replaced by WP-32 | Both trees already ship `--spec-type` (`draft-simple`, `draft-mtp`, …) (Y1 N5). The work is a cohercer flag plus a measurement. |
| §2.3 verify tile `m_tile=16` | **Deferred** | Reopen only if WP-32 shows host-layer verify dominates decode time. |
| Mode 2b `VK_EXT_external_memory_host` import | **Gated** behind probe WP-10; kill expected | Upstream disables AMD host import: "amdgpu re-faults all pages of every imported host allocation on each submission" [H: `llama.cpp-inkling/ggml/src/ggml-vulkan/ggml-vulkan.cpp:4568-4571`, commit `a8d9a7e1`]. GTT accounting of userptr pages is [U]. The plan's import contract also needed shadow tensors (Y1 B3). |
| §2.1 gate/up split | **Kept, generalised** into the in-wave co-execution below | The pair is visible inside one `execute_mul_mat_batch` wave (Y1 N1). |
| Layer order "Vulkan0 runs 0..ngl-1" | **Fixed** | Host/XDNA layers are the **first** `n_layer+1-ngl` layers. Vulkan0 runs the last ones [H: `llama.cpp/src/llama-model.cpp:1350-1354`] (Y1 B2). |
| v2.1 gate "pp512 ≥ 1.25× Mode 2a on 9B" | **Re-based** | 9B fits the GPU, so its baseline is `-ngl 99` Vulkan. Whole-model Amdahl gives ≈1.1× at best [E] (Y1 B4). |
| Inkling "not loadable" | **Fixed** | It loads on `~/llama.cpp-inkling`. Measured NPU dispatches are **0**, and v2 engine work cannot change that (§6). |

### Expected value, stated up front [E]

Prefill gain applies only to host layers.

**27B at `ngl 36`** (Mode 2a: 42.18 t/s pp512, 2.37 TFLOPS wall [M: `README.md:67`, log not traced]):

- Host-layer GEMMs take about 53% of the GEMM time. Formula: 29 layers / 2.37 against 36 layers / 3.36.
- If a co-engine takes a fraction `f` of host GEMM time, whole-model prefill time is `1 − 0.53·f`.
- With `f` ≈ 0.15–0.25, that is ≈1.08–1.15×.

**Decode:** no gain from the engine. The decode lever is speculative decoding through stock flags (WP-32).

**Go/no-go:** WP-07's model, fed by measured rates from WP-11, WP-05 and WP-30, must predict ≥1.05× before WP-21 is enabled by default in any model mode.

---

## 2. Architecture: in-wave co-execution

`ggml_backend_xdna_graph_compute` already collects consecutive NPU-eligible `MUL_MAT`s into `mm_batch` [H: `src/ggml-xdna.cpp:806-822`]. `XdnaExecEngine::execute_mul_mat_batch` splits them into **waves** of mutually independent nodes [H: `src/xdna-exec.cpp:2311-2336`].

The FFN `ffn_gate` and `ffn_up` of one host layer are adjacent and form one wave. The reasons:

- `ggml_swiglu_split(gate, up)` [H: `llama-graph.cpp:1707-1775`];
- graph order is left to right [H: `ggml.c:7135`];
- ACCEL claims only GEMM, MoE and FA [H: `src/ggml-xdna.cpp:1220-1271`].

So do Q/K/V in archs that have separate projections. Adjacency in a real Qwen sched dump is [U]. Optional `ffn_up_s`/`ffn_gate_s` scale tensors would break it [H: `llama-model.cpp:1422-1429`].

v2 runs part of each wave on a **co-engine** while the NPU runs the rest, and joins before the wave ends:

```
graph_compute (sched thread, synchronous: returns only when every dst is written)
 └─ execute_mul_mat_batch: for each wave
      groups   = find_sibling_groups(wave)          (WP-02)
      plan     = plan_wave(wave, table, co, params)  (WP-03)
      run_wave(plan, co, npu_fn, cpu_fn):            (WP-04)
        1. co->submit(task) for each co task         (returns immediately)
             DECLINED / FAILED_PRE_SUBMIT -> task moves to NPU list
        2. npu_fn(task) for each NPU task            (existing T1 path, synchronous, R-9 inside)
        3. co->join()                                (barrier B1)
             FAILED_POST_SUBMIT && recoverable  -> cpu_fn(task) for every co task, after join
             FAILED_POST_SUBMIT && !recoverable -> FAILED_UNRECOVERABLE
```

Co-engines all implement one interface (§3):

- **CPU co-engine** (WP-05): a dedicated second ggml-cpu backend instance on its own worker thread. It computes an **M-slice** (token rows) of a node, reading the same `XDNA_Host` weight.
  - Memory cost: none.
  - Testable today.
  - Its rate is [E]: `XDNA_Host` weights are not CPU_REPACKed, so the 0.7 TFLOPS-eq figure does not apply.
- **Vulkan co-engine** (WP-11): a private Vulkan backend instance on Vulkan0, holding a **GTT replica** of the selected weights (default `ffn_up`) under a byte cap.
  - Activations are copied in and out through private Vulkan buffers.
  - It does not use host import.
  - It usually takes whole nodes (node-level split).
- **Import weight source**: exists only if WP-10 passes (WP-33, deferred).

### Normative invariants (every WP codes against these)

1. **I1.** `graph_compute` returns only after every dst it owns is written. No co-engine work outlives `run_wave`.
2. **I2.** Each dst row range is written by exactly one successful path. After `FAILED_POST_SUBMIT`, those rows are undefined until `cpu_fn` rewrites them.
3. **I3.** `hax_cpu_backend` is used only on the `graph_compute` thread, and never by a co-engine. The CPU co-engine owns a separate `ggml_backend_t` (Y1 N12).
4. **I4.** Co-engine methods are called only from the `graph_compute` thread. Engines may use internal worker threads.
5. **I5.** A Vulkan failure falls back to CPU only before submit. After submit, Vulkan errors are unrecoverable: the shared `VkDevice` means a device loss kills Vulkan0 as well (Y1 B5). `post_submit_failure_recoverable()` is `false` for Vulkan and `true` for CPU.
6. **I6.** Mode `off` (the default) is bit-for-bit v1.0.3 behaviour. No v2 object is created, and the existing CTest suite is unchanged.
7. **I7.** Any cache keyed by a host pointer (replica, import) is dropped by the `XDNA_Host` free hook (WP-20). The hook runs before the XRT BO is destroyed and before `munmap` [H: `src/xdna-buffer.cpp:61-66`].
8. **I8.** No v2 code is built or run on the Inkling path, unless the mode sets `GGML_XDNA_V2_COEXEC`. The Inkling mode never sets it (§6).

---

## 3. Contracts

### 3.1 Header `src/v2/xdna-coexec.hpp` (WP-01 transcribes this exactly; changing it needs orchestrator sign-off)

```cpp
// ggml-xdna v2 co-execution contracts. No XRT or Vulkan headers here.
#pragma once
#include "ggml.h"
#include "ggml-backend.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace xdna::v2 {

// Rows [m_begin, m_end) of node->src[1] and node (dim 1, token rows). Whole node: [0, node->ne[1]).
struct CoTask {
    struct ggml_tensor * node    = nullptr; // GGML_OP_MUL_MAT, 2-D, F32 src1/dst, ne[2] == ne[3] == 1
    int64_t              m_begin = 0;
    int64_t              m_end   = 0;
};

enum class CoStatus : uint8_t {
    OK = 0,
    DECLINED,           // nothing written; caller reroutes the task to the NPU path
    FAILED_PRE_SUBMIT,  // nothing written; caller reroutes the task to the NPU path
    FAILED_POST_SUBMIT, // device work started; dst rows of submitted tasks undefined
};

class CoEngine {
public:
    virtual ~CoEngine() = default;
    virtual const char * name() const noexcept = 0;
    // Pure: no allocation, no device calls, no locks held across calls.
    virtual bool can_run(const struct ggml_tensor * node) const noexcept = 0;
    // Starts the task and returns without waiting for completion.
    virtual CoStatus submit(const CoTask & task) noexcept = 0;
    // Waits for every task submitted since the last join(). Returns OK or FAILED_POST_SUBMIT.
    virtual CoStatus join() noexcept = 0;
    virtual bool post_submit_failure_recoverable() const noexcept = 0;
};

struct ShapeKey {
    enum ggml_type wtype = GGML_TYPE_COUNT;
    int64_t        n     = 0; // src0->ne[1]
    int64_t        k     = 0; // src0->ne[0]
    bool operator==(const ShapeKey & o) const noexcept { return wtype == o.wtype && n == o.n && k == o.k; }
};

struct SplitEntry {
    ShapeKey key;
    double   npu_ns_per_row = 0.0; // wall ns per token row on the NPU path, > 0
    double   co_ns_per_row  = 0.0; // wall ns per token row on the co-engine, > 0
};

class SplitTable {
public:
    // Lines: "<dtype> <N> <K> <npu_ns_per_row> <co_ns_per_row>", whitespace separated.
    // dtype is the ggml_type_name() string ("q4_K", "q6_K", ...). '#' starts a comment. Blank lines ok.
    // Any malformed line: returns false, sets *err (if non-null), table becomes empty.
    // Duplicate keys: the last one wins.
    bool load_tsv(const std::string & text, std::string * err);
    const SplitEntry * find(const ShapeKey & key) const noexcept;
    size_t size() const noexcept;
private:
    std::vector<SplitEntry> entries_;
};

// Groups of >= 2 nodes among nodes[0..n) that are all GGML_OP_MUL_MAT, share src1 (same
// tensor pointer, or same view_src with equal view_offs and shape), and where no member
// reads (directly, via src[] or view_src) another member's dst. Indices into nodes[],
// ascending; groups ordered by first index; each index in at most one group.
struct SiblingGroup { std::vector<size_t> idx; };
std::vector<SiblingGroup> find_sibling_groups(struct ggml_tensor * const * nodes, size_t n);

struct PlanParams {
    int64_t m_align             = 32;     // M-split boundary is a multiple of this
    int64_t min_co_rows         = 64;     // a co share below this is not split off
    double  co_task_overhead_ns = 50000.0;// fixed cost added per co task in the estimate
    bool    allow_node_split    = true;   // whole nodes to the co-engine
    bool    allow_m_split       = true;   // token-row slices to the co-engine
};

struct WavePlan {
    std::vector<CoTask> npu; // run in this order on the NPU path
    std::vector<CoTask> co;  // submitted before the first NPU task
    double est_makespan_ns = 0.0;
};

// Deterministic. co == nullptr, a missing table entry, or !co->can_run(node) => that node
// is entirely NPU. Candidates: all-NPU; node-level (LPT greedy over sibling groups);
// M-split per node with co fraction f = npu_ns/(npu_ns+co_ns) rounded down to m_align.
// Picks the minimum est_makespan_ns = max(sum NPU, sum co + overhead*co_tasks);
// ties prefer fewer co tasks, then all-NPU. Every (node,row) appears exactly once.
WavePlan plan_wave(struct ggml_tensor * const * nodes, size_t n, const SplitTable & table,
                   const CoEngine * co, const PlanParams & p);

enum class WaveResult : uint8_t { OK = 0, OK_WITH_CPU_FALLBACK, FAILED_UNRECOVERABLE };

using NpuRunFn = std::function<bool(const CoTask &)>; // false = unrecoverable failure
using CpuRunFn = std::function<bool(const CoTask &)>; // HAX CPU on the caller thread

struct WaveStats {
    uint32_t npu_tasks = 0, co_tasks = 0, co_rerouted = 0, co_recovered = 0;
    uint64_t wall_ns = 0, co_join_wait_ns = 0;
};

// Order and failure semantics as in plan section 2. Never calls cpu_fn before co->join() returns.
WaveResult run_wave(const WavePlan & plan, CoEngine * co, const NpuRunFn & npu,
                    const CpuRunFn & cpu, WaveStats * stats);

struct CoexecConfig {
    enum class Mode : uint8_t { OFF = 0, CPU, VULKAN } mode = Mode::OFF;
    std::string split_table_path;           // GGML_XDNA_V2_SPLIT_TABLE
    int         cpu_threads   = 4;          // GGML_XDNA_V2_CPU_THREADS, 1..64
    size_t      replica_bytes = 0;          // GGML_XDNA_V2_REPLICA_MB * 2^20
    std::string replica_match = "ffn_up";   // GGML_XDNA_V2_REPLICA_MATCH, substring of src0->name
};
// GGML_XDNA_V2_COEXEC = off|cpu|vulkan (case-insensitive). Unset/invalid => OFF (+1 WARN if invalid).
CoexecConfig coexec_config_from_env();

// Factories. nullptr when unavailable (no CPU device / no "Vulkan0" device / init failure).
// WP-06 provides __attribute__((weak)) defaults of both that return nullptr, in
// xdna-v2-config.cpp. WP-05 / WP-11 provide the strong definitions. This keeps every
// test and the .so linkable before either engine lands.
std::unique_ptr<CoEngine> make_cpu_coengine(int n_threads);
std::unique_ptr<CoEngine> make_vk_coengine(const CoexecConfig & cfg);

} // namespace xdna::v2
```

### 3.2 Buffer free hook `src/v2/xdna-buffer-hook.hpp` (owned by WP-20)

```cpp
#pragma once
#include <cstddef>
namespace xdna::v2 {
using BufferFreeFn = void (*)(void * user, const void * base, size_t size);
// Returns a token > 0; 0 on failure. Thread-safe.
int  buffer_free_listener_add(BufferFreeFn fn, void * user);
void buffer_free_listener_remove(int token);
// Called by xdna-buffer.cpp free_buffer for every non-empty XDNA_Host/XDNA_Excl buffer,
// before the XRT BO is destroyed and before munmap.
void buffer_free_notify(const void * base, size_t size) noexcept;
}
```

### 3.3 Environment (read only by `coexec_config_from_env`)

| Variable | Values | Default |
|---|---|---|
| `GGML_XDNA_V2_COEXEC` | `off`, `cpu`, `vulkan` | `off` |
| `GGML_XDNA_V2_SPLIT_TABLE` | path to TSV (§3.1) | unset: plan_wave sees an empty table, so the run is all-NPU |
| `GGML_XDNA_V2_CPU_THREADS` | 1..64 | 4 |
| `GGML_XDNA_V2_REPLICA_MB` | 0..16384 | 0 (Vulkan co-engine declines everything) |
| `GGML_XDNA_V2_REPLICA_MATCH` | substring | `ffn_up` |

### 3.4 Stats JSON additions (WP-21)

These are added to the existing `GGML_XDNA_STATS_OUT` object, which already has `per_shape` keyed `"<dtype>_n<N>_k<K>"` with `dispatches`, `slices`, `flops` and `us` [H: `src/xdna-exec.cpp:186-194`]:

```
"v2_coexec": {"mode": "cpu|vulkan|off", "waves": u64, "co_tasks": u64, "co_rerouted": u64,
              "co_recovered": u64, "co_join_wait_us": u64, "wall_us": u64,
              "per_shape": {"<dtype>_n<N>_k<K>": {"co_rows": u64, "co_us": u64}}}
```

The NPU rate per row for WP-08 is `npu_ns_per_row = us·1000·2·N·K / flops`. This is derivable, because `flops` sums `2·M·N·K`.

---

## 4. UMA budget (r2)

Formulas from r1 §3 still hold. Changes:

- **"Other" floor = 3.5 GiB** while agents or builds run [E, derived].
  - Today's Inkling stop: 22.75 − 11.9 RSS − 6.85 GTT − 0.56 free ≈ 3.4 GiB.
  - RSS and GTT may double-count touched host-visible mappings, so this is an upper bound on "other" (Y1 N8).
- **Required free margin: ≥ 1.0 GiB MemAvailable** at peak, enforced by a watchdog during every model run.
- **New v2 costs** [E, each gets a measured value in WP-11 or WP-30]:
  - replica bytes R in GTT. R duplicates host bytes, so it costs RAM **and** GTT;
  - private Vulkan context `prealloc_x/y/split_k` ≈ 0.1–0.3 GiB;
  - private activation buffers ≈ `2 · M_max · max(K, N) · 4 B`, which is 2 · 512 · 17408 · 4 ≈ 68 MiB at most [E: `N_max` [U]];
  - the CPU co-engine work buffer, ≈ `M · K` q8_K bytes (a few MiB).

**27B, RAM:** 15.65 weights + R + 1.65 (KV@8k + state + compute) + 3.5 floor + 1.0 margin ≤ 22.75. That gives **R ≤ ≈0.95 GiB** [E] before the private Vulkan context. After its prealloc (≈0.2) and activation buffers (≈0.07), **R ≈ 0.68 GiB** [E].

- That covers `ffn_up` for roughly 10–15 of the ≈29–36 host layers [E: ffn_up ≈ ¼ of a 0.2155 GiB block, [U] until read from the header].
- The CPU co-engine needs no R, so it is the only co-engine that does not shrink the GPU share on 27B.
- WP-07 chooses `(ngl, replica_layers)` jointly, because a replica in GTT pushes blocks off the GPU.

**9B:** RAM is not binding. The Vulkan co-engine only matters if hybrid beats `-ngl 99`, which is doubtful [E].

**Inkling Unbound v3.1 Q4_K_M** (16.55 GiB file, 15.19 GiB experts [M: user]):

- No `--n-cpu-moe` fits with ggml-xdna loaded [M: preflight].
- One run caused a global OOM. One was stopped at 0.56 GiB free [M].
- No v2 memory may be added to this mode.

---

## 5. Work packages

Rules for every WP:

- **File ownership.** A WP edits only the files it owns. A file not in any WP is read-only. `src/ggml-xdna.cpp`, `src/xdna-exec.cpp`, `src/xdna-buffer.cpp`, `CMakeLists.txt` and `scripts/cohercer.py` each have exactly one owner.
- **Test runs.** Every C++ test builds in **both** trees: `-DLLAMA_CPP_DIR=$HOME/llama.cpp` (API v2) and `-DLLAMA_CPP_DIR=$HOME/llama.cpp-inkling` (API v3). Each build gets its own build dir. Tests must pass without XRT (CPU fallback build) unless marked otherwise.
  - Each test keeps VmPeak ≤ 250 MiB. Check it with the `/proc/self/status` pattern already used in `tests/test_hax_routing.cpp`.
  - No test loads a GGUF.
  - Tests that need a GPU or NPU exit with code **77** when the device is absent. CTest marks that as skipped.
- **Builds.** No model load and no GPU/NPU run happens while another agent builds. Model runs hold `flock /tmp/inkling-model.lock` and run under a memory watchdog.
- **Provenance.** Any number put in a doc carries its label.

### Tier A: testable today (no model, no XRT, no GPU, no NPU)

**WP-00: Scaffolding** (first; small)

- **Owns:**
  - `CMakeLists.txt`;
  - `tests/v2/CMakeLists.txt` (new);
  - `tests/v2/test_v2_smoke.cpp` (new);
  - `tools/v2/.keep` (new).
- **Do:**
  - append `file(GLOB GGML_XDNA_V2_SOURCES CONFIGURE_DEPENDS src/v2/*.cpp)` to `GGML_XDNA_SOURCES`;
  - add `src/v2` to the include dirs;
  - `add_subdirectory(tests/v2)`, which runs a `foreach` over `file(GLOB … tests/v2/test_*.cpp)` with the same link line as the existing loop [H: `CMakeLists.txt:258-282`] and `set_tests_properties(... SKIP_RETURN_CODE 77)`;
  - `foreach` over `tools/v2/*.cpp`, one executable each;
  - option `GGML_XDNA_V2_SANITIZE=address|thread|off`, which adds `-fsanitize=` to the `tests/v2` targets only.
- **Test:** `test_v2_smoke` prints the API version and returns 0.
- **Accept:**
  - both trees configure and build;
  - the existing 5 CTests plus `test_api_v3_hardening` are unchanged and still pass;
  - the `.so` symbol list changes only by `xdna::v2::*`.
- **Deps:** none.

**WP-01: Contracts header** (first; parallel with WP-00)

- **Owns:** `src/v2/xdna-coexec.hpp`.
- **Do:** transcribe §3.1 exactly.
- **Test:** `tests/v2/test_v2_header.cpp` (owned): compiles; `static_assert`s on enum values; `ShapeKey ==`.
- **Accept:** compiles in both trees with `-Wall -Wextra` and no warnings.
- **Deps:** none.

**WP-02: Sibling matcher**

- **Owns:** `src/v2/xdna-coexec-match.cpp`, `tests/v2/test_v2_match.cpp`.
- **Contract:** `find_sibling_groups` (§3.1).
- **Tests** use a `no_alloc=true` ggml context only, so no tensor data and tiny memory:
  - (a) build `swiglu_split(mul_mat(Wg,x), mul_mat(Wu,x))` with Qwen 9B shapes (K=4096, N=12288, M=512, Wg/Wu `GGML_TYPE_Q4_K`). Run `ggml_build_forward_expand` and assert that the graph nodes are `[gate, up, swiglu]` in this order, and that the matcher returns one group `{gate, up}`. This settles Y1 N1 at the ggml level;
  - (b) a Q/K/V triple gives one group of 3;
  - (c) `mul(mul_mat(Wg,x), s)` between them, as with `ffn_gate_s`: run the matcher on the full node list and assert no group spans the `MUL`;
  - (d) chain `y = W2·(W1·x)`: no group;
  - (e) `MUL_MAT_ID` nodes (the Inkling fused `gate_up_exps` shape {2304, 2·n_ff, 128}): never grouped;
  - (f) two `src1` views with equal `view_src`+`offs`: grouped. Different offsets: not grouped.
- **Accept:** all pass in both trees.
- **Deps:** WP-01.

**WP-03: Split table and planner**

- **Owns:**
  - `src/v2/xdna-split-table.cpp`;
  - `src/v2/xdna-coexec-plan.cpp`;
  - `tests/v2/test_v2_plan.cpp`.
- **Contract:** `SplitTable::load_tsv`, `plan_wave` (§3.1).
- **Tests:**
  - TSV: good, comments, malformed (non-numeric, wrong field count, unknown dtype, rate ≤ 0) gives empty table plus error;
  - planner, using a stub `CoEngine` defined in the test file:
    - empty table gives all-NPU;
    - `co==nullptr` gives all-NPU;
    - equal rates on a 2-group give node-level 1+1;
    - co 4× slower on a single node gives an M-split with `m_end − m_begin` a multiple of `m_align`, and a co share ≥ `min_co_rows`, else no split;
  - the coverage property: over 1,000 seeded random waves, every (node, row) is covered exactly once, and the output is deterministic on rerun;
  - ties pick fewer co tasks.
- **Accept:** all pass. The planner allocates nothing per call beyond the returned vectors.
- **Deps:** WP-01.

**WP-04: Wave executor and fake engine**

- **Owns:**
  - `src/v2/xdna-coexec-exec.cpp`;
  - `tests/v2/xdna-coexec-fake.hpp` (test double);
  - `tests/v2/test_v2_exec.cpp`.
- **Contract:** `run_wave` (§2 order, invariants I1–I5).
- **Fake engine:** a worker thread with programmable per-task delay. It can force `DECLINED`, `FAILED_PRE_SUBMIT` or `FAILED_POST_SUBMIT`, and has a `recoverable` flag. It writes a per-row pattern into a host dst buffer.
- **Tests:**
  - (1) every row written exactly once, checked with poison values and per-row write counters;
  - (2) `cpu_fn` never runs before `join()` returns (atomic phase flag);
  - (3) a pre-submit failure reroutes to `npu_fn`;
  - (4) a post-submit failure with recoverable=true runs `cpu_fn` on every co task, giving `OK_WITH_CPU_FALLBACK`;
  - (5) recoverable=false gives `FAILED_UNRECOVERABLE`, and `cpu_fn` is never called;
  - (6) `npu_fn` returning false gives `FAILED_UNRECOVERABLE` **after** `join()` (no dangling co work);
  - (7) overlap: with an NPU delay of 20 ms and a co delay of 20 ms, `wall_ns` < 30 ms;
  - (8) stats counters.
- **Accept:**
  - all pass;
  - a `GGML_XDNA_V2_SANITIZE=thread` build of `test_v2_exec` is clean;
  - an `address` build is clean.
- **Deps:** WP-01.

**WP-05: CPU co-engine**

- **Owns:** `src/v2/xdna-coengine-cpu.cpp`, `tests/v2/test_v2_coengine_cpu.cpp`.
- **Contract:**
  - `make_cpu_coengine(n)`: `ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)`, then `ggml_backend_dev_init`, then `ggml_backend_set_n_threads` through the reg proc address. This is the same pattern as `get_hax_cpu_device` [H: `src/ggml-xdna.cpp:467-475,977-1001`].
  - `submit` builds, in a private `no_alloc` context, views of the `src1` and dst rows `[m_begin, m_end)` plus a `MUL_MAT` node with `src0` = the original weight tensor. It queues the job to one worker thread, which runs `ggml_backend_graph_compute` on the private backend.
  - `join` waits for the queue to drain. `post_submit_failure_recoverable()` returns true.
  - `can_run`: `MUL_MAT`; host buffers for `src0`, `src1` and dst; F32 `src1`/dst; contiguous rows.
- **Tests:**
  - quantise a random 256×1024 matrix to Q4_K with `ggml_quantize_chunk`;
  - M=96, split [0,40) on the main thread's own CPU backend and [40,96) on the co-engine;
  - the result must be **bit-identical** to one whole-M CPU compute. Rows are independent, so this is [E] expected; if not bit-identical, use the NMSE ≤ 1e-7 fallback assertion and record why;
  - the engine's backend pointer differs from any other `ggml_backend_t` the test created;
  - 100 submit/join cycles: no thread or fd growth (count `/proc/self/task` and `/proc/self/fd`).
- **Accept:** all pass; TSAN clean.
- **Note:** the NPU path's no-bundle and R-9 CPU fallbacks run on the main `hax_cpu_backend` while co-engine threads are live. That is safe under I3, because the instances differ, but it oversubscribes cores. It is a WP-30 tuning item, not a correctness item.
- **Risk** [U]: concurrent `ggml_graph_compute` from two CPU backend instances is assumed safe, since each has its own cplan and work buffer. The TSAN run settles this.
- **Deps:** WP-01.

**WP-06: v2 config**

- **Owns:** `src/v2/xdna-v2-config.cpp`, `tests/v2/test_v2_config.cpp`.
- **Contract:** `coexec_config_from_env` (§3.3), plus the weak nullptr defaults of `make_cpu_coengine` and `make_vk_coengine` (§3.1 comment).
- **Tests:** a `setenv`/`unsetenv` matrix covering defaults, valid values, out-of-range values (clamped or rejected exactly as in §3.3), and invalid mode (gives OFF plus one warning).
- **Deps:** WP-01.

**WP-07: Budget and Amdahl model** (Python; parallel with everything)

- **Owns:** `scripts/v2_budget.py` (new), `tests/py/test_v2_budget.py` (new).
- **Contract (pure functions, no I/O):**
  - `other_floor_gib() -> 3.5`;
  - `fits(ram_total, gtt_cap, host_bytes, gtt_bytes, kv, compute, replica, vk_prealloc, other_floor, margin) -> (bool, slack_gib)`, where the replica counts in **both** RAM and GTT;
  - `whole_model_prefill_speedup(t_gpu_layers, t_host_layers, co_fraction) -> float`;
  - `choose_ngl_replica(per_layer_bytes, ffn_up_bytes_per_layer, n_layers, rates{gpu,npu,co}, caps) -> (ngl, replica_layers, est_speedup)`, which maximises the estimate subject to `fits`.
- **Tests:**
  - the 27B numbers from §4, **with `vk_prealloc=0` and activations=0**, give R ≤ 0.95 GiB ± 0.05;
  - the same with `vk_prealloc=0.2` GiB and activations 0.07 GiB give R ≈ 0.68 GiB ± 0.05;
  - the Inkling numbers (11.9 RSS + 6.85 GTT + 3.5 floor + 1.0 margin) give `fits == False`;
  - 9B at `-ngl 99` fits;
  - Amdahl with `co_fraction=0` gives 1.0;
  - the README 27B point, given as times (`t_gpu_layers=10.71`, `t_host_layers=12.24`, units arbitrary; derived from 36/3.36 and 29/2.37) with f=0.2, gives 1.12 ± 0.01.
- **Accept:** `pytest tests/py/test_v2_budget.py` passes. No import of `cohercer.py`.
- **Deps:** none.

**WP-08: Split-table generator** (Python)

- **Owns:** `scripts/v2_split_table.py` (new), `tests/py/test_v2_split_table.py` (new), `tests/py/fixtures/v2_*.json` (new).
- **Contract:**
  - input 1: a `GGML_XDNA_STATS_OUT` JSON (§3.4 format; `per_shape` key `"<dtype>_n<N>_k<K>"`);
  - input 2: a co-engine rate JSON `{"engine": "...", "shapes": [{"dtype": "...", "n": .., "k": .., "ns_per_row": ..}]}` from WP-11 or WP-05 tools;
  - output: §3.1 TSV;
  - dtype strings must equal `ggml_type_name()` (`q4_K`, …).
  - The stats writer's dtype spelling, as used in the key, is [U]. Read `src/xdna-exec.cpp:115` and the code that fills `rec.dtype`, and map it.
- **Tests:** fixture round-trip; a shape missing on one side is dropped; zero flops or zero us is dropped with a warning.
- **Deps:** none (the format is in this doc).

### Tier B: GPU needed, no model

These run only with no model loaded and the watchdog active. Peak extra memory per run is ≤ 2.5 GiB.

**WP-10: Host-import probe** (decides Mode 2b)

- **Owns:** `tools/v2/xdna-vk-import-probe.cpp`.
- **Do:**
  - `mmap` anonymous, `MADV_HUGEPAGE`, sizes 0 / 256 MiB / 2 GiB;
  - `ggml_backend_dev_buffer_from_host_ptr(Vulkan0, …)`;
  - time 200 trivial 1-node graph submits+syncs on a private Vulkan backend, using a 4 KiB `ADD` on a normal Vulkan buffer;
  - read `/sys/class/drm/card*/device/mem_info_gtt_used` before and after the import;
  - also test the import of an `XDNA_Host`-style `xrt::ext::bo` userptr region if XRT is present (else skip);
  - output a JSON with the median and p95 submit latency per size, and the GTT delta.
- **Kill Mode 2b** (record it in `docs/review/`) if either holds:
  - median submit latency at 2 GiB exceeds the 0 GiB latency by > 100 µs;
  - GTT delta ≥ 50% of imported bytes.
- **Deps:** WP-00.

**WP-11: Vulkan co-engine and rate tool**

- **Owns:**
  - `src/v2/xdna-coengine-vk.cpp`;
  - `src/v2/xdna-replica-cache.cpp`;
  - `src/v2/xdna-replica-cache.hpp`;
  - `tests/v2/test_v2_coengine_vk.cpp`;
  - `tools/v2/xdna-coengine-rate.cpp`.
- **Contract:**
  - `make_vk_coengine`: lazy `ggml_backend_dev_by_name("Vulkan0")`, then `ggml_backend_dev_init`. Return nullptr if absent.
  - Replica cache: key = `src0` data pointer. Allocate with `ggml_backend_alloc_buffer(ggml_backend_get_default_buffer_type(vk_be), nbytes)`, then build a shadow tensor with `ggml_backend_tensor_alloc` and fill it with `ggml_backend_tensor_set` once. Admit only names matching `replica_match` while the total is ≤ `replica_bytes`, else `DECLINED`. Register the WP-20 free listener, which drops entries in range.
  - `submit`:
    - copy rows into a private Vulkan `x` buffer with `ggml_backend_tensor_set_async`;
    - build a 1-node graph `MUL_MAT(shadow_w, shadow_x) → shadow_y`;
    - `ggml_backend_graph_compute_async`;
    - `ggml_backend_tensor_get_async` into `dst->data + m_begin·nb1`.
  - Before any device call, `ggml_backend_supports_op(vk_be, shadow_node)` must be true, else `FAILED_PRE_SUBMIT`.
  - Any failure before `graph_compute_async` gives `FAILED_PRE_SUBMIT`, and dst is untouched.
  - `join` = `ggml_backend_synchronize`. `post_submit_failure_recoverable()` = false.
  - The private backend is freed in the engine destructor, which WP-21 calls before `hax_cpu_backend` is freed.
- **Tests** (exit 77 if Vulkan0 is absent):
  - parity against the CPU co-engine on a synthetic Q4_K 1024×4096, M=128: NMSE ≤ 3e-5;
  - `replica_bytes=0` gives `DECLINED` and dst untouched;
  - a free-listener call drops the entry, and the next submit re-uploads;
  - 50× create/destroy: `mem_info_gtt_used` back to baseline ± 16 MiB.
- **Rate tool:** times both co-engines per `(dtype, N, K, M)` on synthetic weights (≤ 64 MiB each) and writes the WP-08 input-2 JSON.
- **Deps:** WP-01, WP-00. Code against WP-20's header; a stub is allowed until WP-20 lands.

### Tier C: integration (single owner per file)

**WP-20: Buffer free hook**

- **Owns:**
  - `src/v2/xdna-buffer-hook.hpp`;
  - `src/v2/xdna-buffer-hook.cpp`;
  - `src/xdna-buffer.cpp`;
  - `tests/v2/test_v2_buffer_hook.cpp`.
- **Do:** call `buffer_free_notify(base, mapped_bytes)` in `free_buffer` before XRT BO destruction and before `munmap`. Skip zero-size buffers.
- **Test:**
  - allocate a 1 MiB `XDNA_Host` buffer through the buft API in a no-XRT build (anon-mmap path);
  - the listener receives the base and size;
  - when it fires, the memory is still readable (it reads one byte);
  - after remove, nothing fires.
- **Accept:** the existing `test_api_v3_hardening` and `test_weights_usage` are unchanged and pass.
- **Deps:** WP-00.

**WP-21: graph_compute integration** (the only WP that touches the hot path)

- **Owns:** `src/ggml-xdna.cpp`, `src/xdna-exec.cpp`, `tests/v2/test_v2_integration_cpu.cpp`.
- **Do:**
  - `XdnaBackendContext` gains `std::unique_ptr<xdna::v2::CoEngine> co` and a `SplitTable`, both created lazily on the first wave when the mode is not OFF.
  - In `execute_mul_mat_batch`, per wave: `find_sibling_groups`, `plan_wave`, `run_wave`.
    - `npu_fn` = the existing per-node T1 path. For an M-split it runs on row-view tensors of `src1`/dst.
    - **Tile rule.** T1 picks a tile by ranking the bundled `m_tile`s with `t1_tiling_cost(M, m_tile)` [H: `src/xdna-exec.cpp:1655-1676`]. Each (shape, m_tile) is its own xclbin/hw_context, so a new tile costs a ~180 ms registration [H: `:412-421`]. Rules:
      - set `PlanParams.m_align` per shape to the tile the ranking picks for the **full** M;
      - allow an M-split only if the NPU slice has the same top-ranked tile and is ≥ `min_batch` (the `threshold` in `graph_compute`);
      - otherwise give that node 0 co rows.
      - WP-21 applies this without changing the WP-01 header: for a wave where any node fails the rule, call `plan_wave` with `allow_m_split=false`. The node-level split is unaffected. After planning, assert that every NPU M-slice meets the rule; if one does not, fall back to the all-NPU plan.
    - `cpu_fn` = the existing HAX path on a row view.
  - Free `co` before `hax_cpu_backend` in `ggml_backend_xdna_free`.
  - Add the stats from §3.4.
  - Mode OFF must not construct anything (I6).
- **Tests:** in a no-XRT build with ACCEL mode, run a gate/up/swiglu graph through the XDNA backend `graph_compute` with Q4_K weights in an `XDNA_Host` buffer and M=128:
  - `GGML_XDNA_V2_COEXEC=cpu` output is bit-identical to `off` (or NMSE ≤ 1e-7, matching WP-05);
  - stats show `co_tasks > 0` when the TSV table is supplied;
  - (XRT builds, WP-30) after warm-up, an M-split run registers no new per-shape tile or hw_context compared with coexec=off.
- **Accept:**
  - all existing CTests pass with the mode unset;
  - `test_hax_routing` is unchanged;
  - TSAN build of the integration test is clean.
- **Deps:** WP-02, 03, 04, 05, 06, 20. WP-11 is optional: until it lands, the weak `make_vk_coengine` returns nullptr, and `vulkan` mode logs one warning and runs as `off`.

**WP-22: cohercer integration** (BLOCKED)

- **Blocked until** the user commits or discards the current dirty `scripts/cohercer.py` and `bench/inkling/harness/*`.
- **Owns:** `scripts/cohercer.py`, `tests/py/test_cohercer_cli.py`.
- **Do:**
  - per model mode, an opt-in `coexec` field (default `off` in every mode);
  - preflight calls `v2_budget.fits` with the replica and the 3.5 GiB floor;
  - the Inkling mode **refuses** to launch on no-fit unless `--force` (today it warns and launches anyway [M: memory note]);
  - a `--spec` passthrough per mode (WP-32 decides the defaults).
- **Accept:** the existing Python suite plus new tests for refuse-on-no-fit and the coexec env emission pass.
- **Deps:** WP-07, and the user's decision on the dirty tree.

### Tier D: needs NPU silicon and/or model GGUFs (not runnable today)

| WP | Needs | Gate |
|---|---|---|
| **WP-30** silicon overlap | NPU + GPU, a T1 bundle for one synthetic shape on internal disk [U: bundle location], no model | One gate/up wave: `wall ≤ 0.8 · (t_npu + t_co)` for the CPU and Vulkan co-engines. Record rates for WP-08. |
| **WP-31** model gates | Qwen SSD attached, watchdog | **27B:** pp512 at the WP-07-chosen `(ngl, replica)` ≥ 1.05× the Mode 2a `ngl 36` baseline, rerun the same day; tg not slower than −2%; mean KLD ≤ 0.003 and top-1 ≥ 98.5% against coexec=off (repo G-K3 style); min MemAvailable ≥ 1.0 GiB. **9B:** coexec ships in the 9B mode only if it beats `-ngl 99` Vulkan pp512. Otherwise the 9B mode stays full Vulkan, and that is recorded as the result. |
| **WP-32** spec decode | SSD for Qwen; the Inkling quant decision for Inkling | Stock `--spec-type draft-mtp` [H: value strings at `common/speculative.cpp:33-43` stock, `:73-85` inkling] (27B, which has a `nextn` layer [H: r1 §0.1]) and `draft-simple` with a small draft. Gate: tg ≥ 1.2×, greedy output identical. Whether Inkling has a usable draft or MTP is [U]: read `llama.cpp-inkling/common/speculative.cpp`. Cost: draft KV and compute buffers count in the WP-07 budget. |
| **WP-33** import weight source | WP-10 **passed** | Deferred. Same interface as the replica; no plan until the probe passes. |
| **WP-34** Inkling XDNA-off check | The user's quant decision (the current Q4_K_M does not fit) | Measure the RSS and GTT delta with ggml-xdna loaded vs not loaded in the Inkling mode. If loading gives 0 dispatches and costs > 100 MiB, the mode stops loading it. |

### Order

```
today, parallel:  WP-00, WP-01, WP-07, WP-08
then parallel:    WP-02, WP-03, WP-04, WP-05, WP-06, WP-20      (after WP-01 / WP-00)
GPU, no model:    WP-10, WP-11                                   (any time after WP-00/01)
integration:      WP-21                                          (after 02–06, 20)
blocked:          WP-22 (dirty tree), WP-30 (bundle), WP-31/32 (SSD), WP-34 (quant decision)
```

**Go/no-go before WP-21 defaults to on anywhere:** WP-07's `choose_ngl_replica`, fed with the WP-11 and WP-30 rates, must predict ≥ 1.05×. Otherwise keep coexec as an opt-in experiment and stop investing in it.

---

## 6. Inkling: what v2 can and cannot do

- **Cannot:** any XDNA engine mechanism.
  - Dispatches are 0 [M: `bench/inkling/TUNING.md:37,150`; `BASELINE.md` verdict 3].
  - Experts are fused `ffn_gate_up_exps` `MUL_MAT_ID` [H: `llama.cpp-inkling/src/models/inkling2.cpp:155`], with no T1 `MUL_MAT_ID` route.
  - `ffn_down_exps` is Q8_0 (rejected) or Q5_0 (no NPU type) [H: `src/ggml-xdna.cpp:1083-1085`, `src/xdna-seq.cpp:203-211`].
  - There is no gate/up pair. WP-02 test (e) pins this.
- **Can:**
  - budget correctness and refuse-on-no-fit (WP-07, WP-22);
  - possibly not loading ggml-xdna (WP-34);
  - speculative decoding, if the tree supports it for `inkling2` (WP-32, [U]).
- All of these wait on the user's quant choice for Unbound v3.1. The Q4_K_M file does not fit [M].

## 7. Risks still open

| Risk | Owner WP | Kill / mitigation |
|---|---|---|
| amdgpu userptr re-fault cost | WP-10 | Kill Mode 2b on the thresholds in WP-10. |
| GTT accounting of imports | WP-10 | Same. |
| Private Vulkan work queued behind Vulkan0 work from the previous ubatch (shared in-order queue; host layers run first in each graph) [U] | WP-30/31 | Measure the first-wave `co_join_wait_us` against the steady state. |
| CPU co-engine slows NPU staging or power-shares the package (STAPM) [U] | WP-30 | Tune `GGML_XDNA_V2_CPU_THREADS`, or disable. |
| Concurrent DMA bandwidth (NPU + iGPU + CPU on one LPDDR5X) | WP-30 | Overlap gate ≤ 0.8. |
| Qwen `ffn_*_s` scale tensors break adjacency [U] | WP-31 | Read the GGUF header tensor list (header only) before the run. If present, the grouping is empty and coexec does nothing; that is safe. |
| XRT hw_context slots | none | v2 adds no NPU contexts. Not affected. |
