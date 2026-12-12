#pragma once

#include "ggml-xdna.h"
#include "ggml-backend-impl.h"
#include "ggml-cpu.h"
#include "xdna-config.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#if defined(GGML_XDNA_HAS_XRT)
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_hw_context.h>
#include <xrt/xrt_kernel.h>
#include <xrt/experimental/xrt_ext.h>
#include <xrt/experimental/xrt_kernel.h>
#include <xrt/experimental/xrt_xclbin.h>
#endif

namespace xdna {

namespace v2 {
class CoEngine;
class SplitTable;
} // namespace v2

// v2 co-execution telemetry hook (implemented in src/xdna-exec.cpp).
void xdna_stats_set_v2_mode(const char * mode) noexcept;

// ============================================================================
// Constants (R-2, R-3, R-5, R-6, R-9)
// ============================================================================
constexpr size_t   XDNA_BUF_ALIGNMENT       = 256;                      // R-3: 64B ShimDMA + 256B Vulkan SB
constexpr size_t   XDNA_PAGE_ALIGNMENT      = 4096;                     // R-3: page-aligned mmap for userptr
constexpr size_t   XDNA_SOFT_MAX_BUF_BYTES  = 2ULL * 1024 * 1024 * 1024;// R-3: 2 GiB soft max
constexpr int32_t  XDNA_DEFAULT_MIN_BATCH   = 32;                       // R-6: matches Vulkan offload threshold

// AIE2P Krackan 1 8x4 Compute Tile Geometry (R-5)
constexpr uint32_t XDNA_TILE_M              = 64;
constexpr uint32_t XDNA_TILE_M_SMALL        = 32;  // XGEMM-S tail companion
constexpr uint32_t XDNA_TILE_K              = 64;
constexpr uint32_t XDNA_TILE_N              = 32;  // 32 keeps double-buffered L1 <= 47 KB (< 64 KB)
constexpr uint32_t XDNA_TILE_N_Q6K          = 16;  // Q6_K uses n_core=16 (N_macro=128) to stay <= 64 KB L1
constexpr uint32_t XDNA_ARRAY_COLS          = 8;
constexpr uint32_t XDNA_ARRAY_ROWS          = 4;
constexpr uint32_t XDNA_M_STEP              = 64;  // per array invocation (32 for XGEMM-S)
constexpr uint32_t XDNA_N_STEP              = XDNA_TILE_N * XDNA_ARRAY_COLS;     // 256
constexpr uint32_t XDNA_N_STEP_Q6K          = XDNA_TILE_N_Q6K * XDNA_ARRAY_COLS; // 128
constexpr uint32_t XDNA_K_STEP              = XDNA_TILE_K * XDNA_ARRAY_ROWS;     // 256
constexpr uint32_t XDNA_APR_K_CHUNK         = 4096; // K1.5 MemTile APR outer K-chunk limit
constexpr size_t   XDNA_DEFAULT_MEM_RESERVE = 3072ULL * 1024 * 1024; // R-3: 3 GiB host reserve floor

// Fault / TDR Latch Parameters (R-9)
constexpr size_t   XDNA_MAX_FAULTS_WINDOW   = 3;
constexpr int64_t  XDNA_FAULT_WINDOW_SEC    = 600; // 10 minutes
constexpr int64_t  XDNA_MIN_TIMEOUT_MS      = 50;

// ============================================================================
// Logging Helper
// ============================================================================
enum class LogLevel : int32_t {
    NONE  = 0,
    ERROR = 1,
    WARN  = 2,
    INFO  = 3,
    DEBUG = 4,
};

// ============================================================================
// Environment & Runtime Configuration
// ============================================================================
// V3-R2: per-quant override for the ACCEL N gate (GGML_XDNA_MIN_N_<TYPE>, e.g.
// GGML_XDNA_MIN_N_Q6_K). An override wins over the global GGML_XDNA_MIN_N, and a value of
// 0 disables the gate for that dtype.
struct XdnaMinNOverride {
    ggml_type type  = GGML_TYPE_COUNT;
    int32_t   min_n = 0;
};

// Per-dtype override for the ACCEL max-M gate (GGML_XDNA_T1_MAX_M_<TYPE>, e.g.
// GGML_XDNA_T1_MAX_M_Q6K). An override wins over the global GGML_XDNA_T1_MAX_M; 0 = no limit.
struct XdnaMaxMOverride {
    ggml_type type  = GGML_TYPE_COUNT;
    int32_t   max_m = 0;
};

struct XdnaConfig {
    bool        disabled          = false; // GGML_XDNA_DISABLE=1
    bool        accel_mode        = false; // GGML_XDNA_MODE=accel -> ACCEL, else IGPU (R-1)
    bool        npu_decode        = false; // GGML_XDNA_NPU_DECODE=1 (opt-in M<32 NPU GEMV)
    bool        enable_repack     = false; // GGML_XDNA_ENABLE_REPACK=1 (opt-in XDNA_Excl R-2)
    bool        inject_fault      = false; // GGML_XDNA_INJECT_FAULT=1 (R-9 test hook)
    bool        enable_fa         = false; // GGML_XDNA_ENABLE_FA=1 (K4 FLASH_ATTN_EXT prefill)
    bool        claim_mul_mat_id  = false; // GGML_XDNA_CLAIM_MUL_MAT_ID=1 (ACCEL MoE claim; D5=0)
    int32_t     min_batch         = XDNA_DEFAULT_MIN_BATCH; // GGML_XDNA_MIN_BATCH (R-6)
    // V3-R2: N-aware ACCEL gate. N is the MUL_MAT output width / weight row count
    // (src0->ne[1]), i.e. the "n" of the per-shape stats keys q4k_n256_k1536. Refuse NPU
    // admission when N < min_n. 0 = disabled (default: routing is bit-identical to R2).
    int32_t     min_n             = 0;     // GGML_XDNA_MIN_N
    XdnaMinNOverride min_n_overrides[8];   // GGML_XDNA_MIN_N_<TYPE> (per-quant override wins)
    int32_t     min_n_override_count = 0;

    bool min_n_enabled() const noexcept { return min_n > 0 || min_n_override_count > 0; }

    // Max-M gate. M is the token rows of a MUL_MAT (src1->ne[1]). Refuse NPU admission when
    // M > max_m: the T1 q6k kernel is dequant-bound (cost ~ weight bytes, independent of M),
    // so past a dtype-specific M the in-process CPU path is faster. 0 = no limit (default;
    // routing is bit-identical to builds without the gate).
    int32_t     max_m             = 0;     // GGML_XDNA_T1_MAX_M
    XdnaMaxMOverride max_m_overrides[8];   // GGML_XDNA_T1_MAX_M_<TYPE> (per-quant override wins)
    int32_t     max_m_override_count = 0;

    bool max_m_enabled() const noexcept { return max_m > 0 || max_m_override_count > 0; }

    // Per-dtype limit: a matching override wins even when it is 0 (no limit for that type),
    // otherwise fall back to the global GGML_XDNA_T1_MAX_M.
    int32_t max_m_for(ggml_type type) const noexcept {
        for (int32_t i = 0; i < max_m_override_count; ++i) {
            if (max_m_overrides[i].type == type) {
                return max_m_overrides[i].max_m;
            }
        }
        return max_m;
    }

    // Per-dtype threshold: a matching override wins even when it is 0 (gate off for that type),
    // otherwise fall back to the global GGML_XDNA_MIN_N.
    int32_t min_n_for(ggml_type type) const noexcept {
        for (int32_t i = 0; i < min_n_override_count; ++i) {
            if (min_n_overrides[i].type == type) {
                return min_n_overrides[i].min_n;
            }
        }
        return min_n;
    }

    int32_t     log_level         = 2;     // GGML_XDNA_LOG_LEVEL
    int32_t     cpu_threads       = 0;     // GGML_XDNA_THREADS (0 = auto physical cores)
    size_t      max_mem_bytes     = 0;     // GGML_XDNA_MAX_MEM_MB (0 = 50% MemTotal)
    size_t      mem_reserve_bytes = XDNA_DEFAULT_MEM_RESERVE; // GGML_XDNA_MEM_RESERVE_MB (default 3072)
    std::string cache_dir;                 // GGML_XDNA_CACHE_DIR (~/.cache/ggml-xdna)
    std::string xclbin_dir;                // GGML_XDNA_XCLBIN_DIR
    XdnaT1Config t1;                       // profiles / T2 gate / telemetry (xdna-config.h)

    static XdnaConfig from_env();
    static const XdnaConfig & get();
    static void reload_from_env();
};

// V3-R2: internal N-gate predicate (N = weight rows / output width, src0->ne[1]).
// Declared here so the CTest suite can exercise the predicate directly. It is defined with
// hidden visibility in src/ggml-xdna.cpp: the C++ tests link ggml-xdna-objs and resolve it,
// while libggml-xdna.so gains no exported symbol (the plugin ABI is unchanged).
#if defined(__GNUC__)
#    define XDNA_INTERNAL_API __attribute__((visibility("hidden")))
#else
#    define XDNA_INTERNAL_API
#endif
XDNA_INTERNAL_API bool mul_mat_n_below_gate(const XdnaConfig & cfg, const struct ggml_tensor * op) noexcept;
// Max-M gate predicate: true when `m` (token rows, src1->ne[1]) exceeds the dtype's limit.
XDNA_INTERNAL_API bool mul_mat_m_above_gate(const XdnaConfig & cfg, const struct ggml_tensor * op, int64_t m) noexcept;

#define XDNA_LOG(lvl, fmt, ...)                                                        \
    do {                                                                               \
        if (static_cast<int32_t>(lvl) <= ::xdna::XdnaConfig::get().log_level) {        \
            std::fprintf(stderr, "[ggml-xdna] " fmt "\n", ##__VA_ARGS__);              \
        }                                                                              \
    } while (0)

// ============================================================================
// Per-Device Context (Strictly Device-Scoped — R-1)
// ============================================================================
struct XdnaDeviceContext {
    int32_t                  dev_index       = 0;
    std::string              accel_node;     // e.g. "/dev/accel/accel0"
    std::string              name;           // e.g. "XDNA0"
    std::string              description;    // e.g. "AMD Ryzen AI NPU (Krackan1 AIE2P 8x6)"
    uint32_t                 num_cols        = 8;
    uint32_t                 num_rows        = 6;
    uint32_t                 aie_mhz         = 1250;
    uint32_t                 hclock_mhz      = 1000;
    uint32_t                 tdr_timeout_ms  = 2500;
    size_t                   total_mem_bytes = 16ULL * 1024 * 1024 * 1024;
    bool                     xrt_available   = false;
    bool                     skip_weight_sync= false; // calibrated if userptr snooping coherent

#if defined(GGML_XDNA_HAS_XRT)
    std::shared_ptr<xrt::device> xrt_dev;
#endif

    // Device-level execution serialization mutex (R-1 / R-9: serializes concurrent
    // multi-backend callers like ViT + LLM or speculative target + draft)
    mutable std::mutex       exec_mu;

    std::atomic<int32_t>     active_instances{0};
    std::atomic<size_t>      allocated_bytes{0};

    // Fault / TDR health latch (R-9)
    mutable std::mutex       fault_mu;
    std::deque<std::chrono::steady_clock::time_point> fault_timestamps;
    std::atomic<uint32_t>    total_faults{0};
    std::atomic<bool>        unhealthy{false};

    // Buffer types owned by this device (R-2, R-3)
    ggml_backend_buffer_type_t host_buft     = nullptr;
    ggml_backend_buffer_type_t excl_buft     = nullptr;
    ggml_backend_buffer_type_t extra_bufts[2]= {nullptr, nullptr};

    bool record_fault() noexcept {
        try {
            const auto now = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lk(fault_mu);
            total_faults.fetch_add(1, std::memory_order_relaxed);
            fault_timestamps.push_back(now);
            while (!fault_timestamps.empty() &&
                   std::chrono::duration_cast<std::chrono::seconds>(now - fault_timestamps.front()).count() >
                       XDNA_FAULT_WINDOW_SEC) {
                fault_timestamps.pop_front();
            }
            if (fault_timestamps.size() >= XDNA_MAX_FAULTS_WINDOW) {
                unhealthy.store(true, std::memory_order_release);
            }
            return unhealthy.load(std::memory_order_acquire);
        } catch (...) {
            unhealthy.store(true, std::memory_order_release);
            return true;
        }
    }

    void reset_health() noexcept {
        std::lock_guard<std::mutex> lk(fault_mu);
        fault_timestamps.clear();
        total_faults.store(0, std::memory_order_relaxed);
        unhealthy.store(false, std::memory_order_release);
    }
};

// ============================================================================
// Module 1: Buffer & BO Management (src/xdna-buffer.cpp)
// ============================================================================
enum class XdnaBoKind : uint8_t {
    USERPTR_EXT        = 0, // xrt::ext::bo importing anonymous mmap + MADV_HUGEPAGE
    HOST_ONLY_SHARE    = 1, // xrt::bo::flags::host_only (AMDXDNA_BO_SHARE)
    ANON_MMAP_FALLBACK = 2, // Pure host mmap when XRT device unavailable / unit test
};

struct XdnaBufferContext {
    XdnaDeviceContext *          dev_ctx        = nullptr;
    void *                       base_ptr       = nullptr;
    size_t                       size           = 0;
    size_t                       mapped_bytes   = 0;
    XdnaBoKind                   bo_kind        = XdnaBoKind::ANON_MMAP_FALLBACK;
    uint64_t                     bo_dev_addr    = 0;
    std::atomic<bool>            weights_dirty{true}; // R-3: true on alloc/set/memset/clear
    mutable std::mutex           sync_mutex;          // R-3: guards first-use SYNC_BO under concurrency
    ggml_backend_buffer_usage    usage          = GGML_BACKEND_BUFFER_USAGE_ANY;
    bool                         is_excl_repack = false;
    bool                         owns_mmap      = false;

#if defined(GGML_XDNA_HAS_XRT)
    std::unique_ptr<xrt::bo>     bo;
#endif
};

ggml_backend_buffer_type_t xdna_create_host_buft(XdnaDeviceContext * dev_ctx, ggml_backend_dev_t dev);
ggml_backend_buffer_type_t xdna_create_excl_buft(XdnaDeviceContext * dev_ctx, ggml_backend_dev_t dev);
bool                       xdna_is_xdna_host_buft(ggml_backend_buffer_type_t buft) noexcept;
bool                       xdna_is_xdna_excl_buft(ggml_backend_buffer_type_t buft) noexcept;
XdnaBufferContext *        xdna_get_buffer_ctx(const struct ggml_tensor * t, size_t * out_byte_offset) noexcept;
bool                       xdna_sync_buffer_if_dirty(XdnaBufferContext * buf_ctx) noexcept;

// ============================================================================
// Module 2: Activation Staging & MoE Gather/Scatter (src/xdna-stage.cpp)
// ============================================================================
size_t xdna_pad_m(size_t m_real) noexcept;
size_t xdna_pad_n(size_t n_real) noexcept;
size_t xdna_pad_n_for_dtype(size_t n_real, ggml_type wtype) noexcept; // Q6_K -> 128, others -> 256

void xdna_f32_to_bf16_row(const float * src, uint16_t * dst_bf16, size_t n) noexcept;
void xdna_f16_to_bf16_row(const ggml_fp16_t * src, uint16_t * dst_bf16, size_t n) noexcept;
float xdna_bf16_to_f32_scalar(uint16_t bits) noexcept;

// AVX-512 / scalar in-place FP32 accumulation: dst[i] += partial[i] (K1.5 APR K > 4096 chunks)
void xdna_accumulate_f32_row(float * dst, const float * partial, size_t n) noexcept;

// Converts src1 slice [K, M_real] at (batch_idx0, batch_idx1) to row-major BF16 [M_padded, K],
// zero-filling [M_real .. M_padded) rows.
void xdna_stage_activations_bf16(
    const struct ggml_tensor * src1,
    uint16_t *                 dst_bf16,
    int64_t                    K,
    int64_t                    M_real,
    int64_t                    M_padded,
    int64_t                    batch_idx0,
    int64_t                    batch_idx1) noexcept;

// Converts a K-subrange [k_offset .. k_offset + k_len) and M-subrange [m_offset .. m_offset + m_real)
// into row-major BF16 [m_padded, k_len] (supports K > 4096 APR chunks & XGEMM-L/S tail splits).
void xdna_stage_activations_bf16_subrange(
    const struct ggml_tensor * src1,
    uint16_t *                 dst_bf16,
    int64_t                    k_offset,
    int64_t                    k_len,
    int64_t                    m_offset,
    int64_t                    m_real,
    int64_t                    m_padded,
    int64_t                    batch_idx0,
    int64_t                    batch_idx1) noexcept;

// Copies valid [M_real, N_real] out of row-major FP32 [M_padded, N_padded] into dst slice.
void xdna_unstage_output_f32(
    const float *        src_c_padded,
    struct ggml_tensor * dst,
    int64_t              N_real,
    int64_t              N_padded,
    int64_t              M_real,
    int64_t              batch_idx0,
    int64_t              batch_idx1) noexcept;

// Accumulates (or writes when accumulate==false) valid [m_real, N_real] at [m_offset..] into dst slice.
void xdna_unstage_output_f32_subrange(
    const float *        src_c_padded,
    struct ggml_tensor * dst,
    int64_t              N_real,
    int64_t              N_padded,
    int64_t              m_offset,
    int64_t              m_real,
    int64_t              batch_idx0,
    int64_t              batch_idx1,
    bool                 accumulate) noexcept;

struct XdnaExpertAssignment {
    int32_t token_col = 0; // column in src1 (ne11 / ne12)
    int32_t slot_idx  = 0; // active expert slot (0 .. n_expert_used-1)
};

struct XdnaExpertGroup {
    int32_t                           expert_id = 0;
    std::vector<XdnaExpertAssignment> assignments;
};

std::vector<XdnaExpertGroup> xdna_group_mul_mat_id(
    const struct ggml_tensor * ids,
    int32_t                    n_expert);

void xdna_gather_expert_activations_bf16(
    const struct ggml_tensor * src1,
    const XdnaExpertGroup &    group,
    uint16_t *                 dst_bf16,
    int64_t                    K,
    int64_t                    M_padded) noexcept;

void xdna_scatter_expert_output_f32(
    const float *              src_c_padded,
    struct ggml_tensor *       dst,
    const XdnaExpertGroup &    group,
    int64_t                    N_real,
    int64_t                    N_padded) noexcept;

// ggml_mul_mat_id() passes id -1 for an unused expert slot, and either id op may
// receive any int32. The reference ggml-cpu (llama.cpp-inkling ggml-cpu.c:1801,
// repack.cpp:4858) zeroes a -1 MUL_MAT_ID destination row and skips that slot;
// stock llama.cpp has no such case and indexes its row table with the raw id
// (out of bounds once -DNDEBUG removes the guarding assert()). Neither tree
// bounds an ADD_ID id against its bias rows. Ids this backend hands to a CPU
// must therefore be in range, and a MUL_MAT_ID row selected by an id outside
// [0, n_expert) must be left zero.
void xdna_zero_negative_id_rows(struct ggml_tensor * dst) noexcept;

// Zeroes every dst row whose MUL_MAT_ID ids entry is >= n_expert. The NPU grouping
// drops such an id, so without this its row would stay uninitialised.
void xdna_zero_out_of_range_id_rows(struct ggml_tensor * dst) noexcept;

// Presents a CPU fallback with a MUL_MAT_ID / ADD_ID node whose ids are all in
// range, so a CPU that cannot represent them never indexes out of bounds. The
// graph's own source tensors are never modified: a rewritten node is a shadow
// copy backed by private storage.
//
//   * MUL_MAT_ID substitutes expert 0 for every id outside [0, n_expert). That
//     result is only a placeholder, so the caller must zero every destination row
//     those ids select right after the node's compute and before any later node
//     consumes it.
//   * ADD_ID copies src0 for an unused slot, so a plain expert substitution is
//     wrong: the shadow appends one all-zero bias row and redirects every
//     out-of-range id there, and the CPU then computes src0 + 0. No post-pass is
//     needed. The bias keeps one row per expert (src1->ne[1] == n_expert), which
//     is independent of ids->ne[0] (n_expert_used).
//
// An id >= n_expert in a MUL_MAT_ID, or >= the ADD_ID bias row count, is likewise
// out of range and gets the same treatment (redirect plus, for MUL_MAT_ID, zero);
// only a MUL_MAT_ID -1 keeps the reference CPU's zeroed-skip meaning.
//
// prepare() reads live ids and live bias, so it must only be called once every
// earlier node of the graph has computed. A node that needs no rewrite allocates
// nothing, so a run with no id consumer stays allocation-free.
#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
class XdnaCpuIdPatcher {
public:
    XdnaCpuIdPatcher() = default;

    // Decides and, when needed, builds the rewrite for one node. Returns false
    // when the node needs a rewrite this class cannot express: the caller must
    // then fail the compute instead of dispatching the node with raw ids.
    bool prepare(struct ggml_tensor * node);

    // False when the node needs no rewrite; dispatch the original node then.
    bool any_patched() const noexcept { return patched_ != nullptr; }

    // The tensor to dispatch: the original node, or its patched shadow.
    struct ggml_tensor * node() const noexcept { return patched_ != nullptr ? &shadow_->node : plain_; }

    // True when the node's out-of-range rows still have to be zeroed once its CPU
    // compute has run (MUL_MAT_ID only; a patched ADD_ID is already exact).
    bool needs_post_zero() const noexcept {
        return patched_ != nullptr && patched_->op == GGML_OP_MUL_MAT_ID;
    }

    // Zeroes the rows the original ids select out of range. Only valid once the
    // node's compute has run, and required before any later node reads them.
    void zero_skipped_rows() const;

private:
    struct Shadow {
        std::vector<int32_t>  values; // private ids storage (kept 4-byte aligned)
        std::vector<float>    bias;   // ADD_ID src[1] copy plus one all-zero row
        struct ggml_tensor    ids{};
        struct ggml_tensor    bias_t{};
        struct ggml_tensor    node{};
    };

    bool shadow_mul_mat_id(Shadow & sh, const struct ggml_tensor * node);
    bool shadow_add_id(Shadow & sh, const struct ggml_tensor * node);

    // unique_ptr keeps the Shadow (and the tensors pointing into it) address
    // stable, and allocates only when a rewrite is actually needed.
    std::unique_ptr<Shadow> shadow_;
    struct ggml_tensor *    plain_   = nullptr;
    // The original node while shadow_ is in use, nullptr when nothing was patched.
    struct ggml_tensor *    patched_ = nullptr;
};
#endif // !GGML_XDNA_CPU_ACCEPTS_NEG_IDS

// ============================================================================
// Module 3: Instruction Sequencer & Static BD Checker (src/xdna-seq.cpp)
// ============================================================================
struct XdnaKernelShapeKey {
    ggml_type wtype        = GGML_TYPE_F16;
    uint32_t  M_padded     = 64;
    uint32_t  N_padded     = 256;
    uint32_t  K            = 256;
    uint8_t   num_cols     = 8;     // 8 (full Krackan1) or 4 (half partition, M_macro=128)
    bool      coalesce_2r  = false; // Q6_K odd-(K/256) 2-row coalesced ShimDMA (2*nb1 % 4 == 0)
    bool      accumulate_c = false; // K1.5 APR outer K > 4096 chunk accumulation flag

    bool operator==(const XdnaKernelShapeKey & o) const noexcept {
        return wtype == o.wtype && M_padded == o.M_padded && N_padded == o.N_padded &&
               K == o.K && num_cols == o.num_cols && coalesce_2r == o.coalesce_2r &&
               accumulate_c == o.accumulate_c;
    }
};

struct XdnaInstPatchPoint {
    uint32_t word_offset_lo = 0; // index in uint32_t inst stream for low 32 bits of 64-bit host addr
    uint32_t word_offset_hi = 0; // index in uint32_t inst stream for high 32 bits
    uint8_t  arg_index      = 0; // 0 = A (stage), 1 = B (weight base), 2 = C (output stage)
    uint64_t byte_addend    = 0; // tile/column byte offset added to base_addr
};

struct XdnaInstSequence {
    XdnaKernelShapeKey              key;
    std::vector<uint32_t>           words;
    std::vector<XdnaInstPatchPoint> patches;
    std::string                     xclbin_path;
    std::string                     kernel_name;
    size_t                          expected_a_bytes = 0;
    size_t                          expected_b_bytes = 0;
    size_t                          expected_c_bytes = 0;
};

struct XdnaBdValidationResult {
    bool        ok              = false;
    std::string error_msg;
    size_t      shim_mm2s_bytes = 0; // A + B read bytes
    size_t      shim_s2mm_bytes = 0; // C write bytes
    uint32_t    lock_acquires   = 0;
    uint32_t    lock_releases   = 0;
    uint32_t    bd_count        = 0;
    // Filled for mlir-aie v0.1 streams only (all zero for v1.0).
    bool        v01             = false;
    size_t      arg_extent[3]   = { 0, 0, 0 }; // highest byte the DMAs touch in A / B / C
    uint8_t     mm2s_arg_mask   = 0;           // bit i: argument i is read by the device
    uint8_t     s2mm_arg_mask   = 0;           // bit i: argument i is written by the device
};

XdnaBdValidationResult xdna_validate_inst_stream(
    const uint32_t * words,
    size_t           n_words,
    size_t           expected_a_bytes,
    size_t           expected_b_bytes,
    size_t           expected_c_bytes) noexcept;

bool xdna_build_or_load_sequence(
    const XdnaDeviceContext &  dev_ctx,
    const XdnaKernelShapeKey & key,
    XdnaInstSequence &         out_seq,
    std::string *              err_out = nullptr);

void xdna_patch_sequence_addresses(
    std::vector<uint32_t> &                 words,
    const std::vector<XdnaInstPatchPoint> & patches,
    uint64_t                                addr_a,
    uint64_t                                addr_b,
    uint64_t                                addr_c) noexcept;

bool xdna_dtype_supported_by_npu(ggml_type wtype) noexcept;

// ============================================================================
// Module 4: XRT Execution & TDR Fault-Recovery Engine (src/xdna-exec.cpp)
// ============================================================================
enum class XdnaDispatchStatus : uint8_t {
    OK_NPU               = 0, // Executed on XDNA2 NPU
    OK_CPU_FALLBACK      = 1, // Executed on stock ggml-cpu (e.g. xclbin not yet compiled)
    RECOVERED_FROM_FAULT = 2, // NPU faulted/timed out -> aborted, recreated ctx, recomputed on CPU (R-9)
    FAILED_UNRECOVERABLE = 3,
};

struct XdnaBatchStats {
    uint32_t ops_total           = 0;
    uint32_t ops_npu             = 0;
    uint32_t ops_cpu_fallback    = 0;
    uint32_t ops_fault_recovered = 0;
    uint32_t src1_dedup_hits     = 0; // shared-src1 staging conversions skipped
    uint32_t runlist_batches     = 0; // xrt::runlist submissions executed
};

class XdnaExecEngine {
public:
    explicit XdnaExecEngine(XdnaDeviceContext * dev_ctx);
    ~XdnaExecEngine();

    XdnaExecEngine(const XdnaExecEngine &) = delete;
    XdnaExecEngine & operator=(const XdnaExecEngine &) = delete;

    bool has_xclbin_for_dtype(ggml_type wtype) const noexcept;
    // no_npu_kernel (optional): set when the op is otherwise eligible but no compiled kernel
    // path can run its shape, so the caller can still count it as a CPU fallback.
    bool supports_mul_mat_shape(const struct ggml_tensor * op, bool * no_npu_kernel = nullptr) const noexcept;
    bool supports_flash_attn_shape(const struct ggml_tensor * op) const noexcept;

    XdnaDispatchStatus execute_mul_mat(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend) noexcept;

    // Batched dispatch for a contiguous group of NPU-eligible MUL_MAT nodes (e.g., wq/wk/wv,
    // ffn_gate/ffn_up): groups by weight dtype to avoid Q4_K<->Q6_K ctx switches, deduplicates
    // shared-src1 BF16 staging, and submits via xrt::runlist when multiple runs share an xclbin.
    XdnaDispatchStatus execute_mul_mat_batch(
        struct ggml_tensor * const * nodes,
        size_t                       n_nodes,
        ggml_backend_t               hax_cpu_backend,
        XdnaBatchStats *             stats_out = nullptr,
        xdna::v2::CoEngine *         v2_co     = nullptr,
        const xdna::v2::SplitTable * v2_table  = nullptr) noexcept;

    XdnaDispatchStatus execute_mul_mat_id(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend) noexcept;

    // K4 Flash-Attention prefill dispatch (with seamless HAX CPU fallback when xfa_prefill.xclbin absent)
    XdnaDispatchStatus execute_flash_attn_ext(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend) noexcept;

    void synchronize() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace xdna
