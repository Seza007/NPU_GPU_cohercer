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
