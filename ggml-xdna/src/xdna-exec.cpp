#include "xdna_common.hpp"
#include "xdna-cache.hpp"
#include "xdna-coexec.hpp"
#include "xdna-buffer-hook.hpp"
#if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <locale>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <unistd.h>

namespace xdna {

// ============================================================================
// Live dispatch telemetry (GGML_XDNA_STATS / GGML_XDNA_STATS_OUT)
// ============================================================================
namespace {

struct StatsShape {
    uint64_t dispatches = 0;
    uint64_t slices     = 0;
    uint64_t flops      = 0;
    uint64_t ns         = 0;
};

struct StatsV2Shape {
    uint64_t co_rows = 0;
    uint64_t co_ns   = 0;
};

struct StatsV2 {
    std::string mode            = "off";
    uint64_t    waves           = 0;
    uint64_t    co_tasks        = 0;
    uint64_t    co_rerouted     = 0;
    uint64_t    co_recovered    = 0;
    uint64_t    co_join_wait_ns = 0;
    uint64_t    wall_ns         = 0;
    std::map<std::string, StatsV2Shape> per_shape;
};

struct StatsState {
    std::mutex   mu;
    XdnaT1Config cfg;                 // snapshot: the atexit dump must not touch XdnaConfig
    bool         accel_mode = false;
    bool         atexit_set = false;
    uint64_t     generation = 1;
    uint64_t     dumped     = 0;
    // WP-M2: staging BO bytes (ring, batch slots, a_pool, instruction BOs). Updated on
    // every allocation/release; only emitted when v2 co-execution or the staging env
    // flag is on (D7 option a), so the default v1.0.3 JSON stays byte-identical (I6).
    uint64_t     staging_now  = 0;
    uint64_t     staging_peak = 0;
    StatsShape   total;
    uint64_t     kernel_ns          = 0;
    uint64_t     fallback_no_bundle = 0;
    uint64_t     fallback_other     = 0;
    uint64_t     hw_faults          = 0;
    std::map<std::string, StatsShape> per_shape;
    StatsV2      v2;
};

StatsState & stats_state() {
    static StatsState * s = new StatsState; // leaked on purpose: outlives every atexit handler
    return *s;
}

void stats_atexit_handler() {
    xdna_stats_dump();
}

// Runs fn(state) under the lock when telemetry is enabled.
template <typename Fn>
void with_stats(Fn && fn) noexcept {
    try {
        const XdnaConfig & cfg = XdnaConfig::get();
        if (!cfg.t1.telemetry_enabled()) {
            return;
        }
        StatsState & s = stats_state();
        std::lock_guard<std::mutex> lk(s.mu);
        s.cfg        = cfg.t1;
        s.accel_mode = cfg.accel_mode;
        if (!s.atexit_set) {
            s.atexit_set = std::atexit(stats_atexit_handler) == 0;
        }
        fn(s);
    } catch (...) {
    }
}

std::string json_escape(const std::string & in) {
    std::string out;
    for (const char c : in) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        if (static_cast<unsigned char>(c) >= 0x20) {
            out += c;
        }
    }
    return out;
}

// D7(a): the staging keys are opt-in even when telemetry is on, unless v2 co-execution
// already widened the document. Accepts the same spellings as parse_env_bool().
bool staging_stats_env_on() noexcept {
    const char * v = std::getenv("GGML_XDNA_STATS_STAGING");
    if (!v || !v[0]) {
        return false;
    }
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

} // namespace

// ============================================================================
// WP-M2: staging BO byte accounting
//
// The staging rings are per-exec-engine but the counters are process-wide, so a
// stats dump reports the live and high-water marks across every backend. These
// helpers are hidden: the C++ tests link ggml-xdna-objs directly and exercise
// them, while libggml-xdna.so gains no exported symbol (the plugin ABI is
// unchanged). Updates happen only on BO allocation/release, never per op.
// ============================================================================
#if defined(__GNUC__)
#    define XDNA_INTERNAL __attribute__((visibility("hidden")))
#else
#    define XDNA_INTERNAL
#endif

XDNA_INTERNAL void xdna_staging_add(uint64_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    StatsState & s = stats_state();
    std::lock_guard<std::mutex> lk(s.mu);
    s.staging_now += bytes;
    if (s.staging_now > s.staging_peak) {
        s.staging_peak = s.staging_now;
    }
}

XDNA_INTERNAL void xdna_staging_sub(uint64_t bytes) noexcept {
    if (bytes == 0) {
        return;
    }
    StatsState & s = stats_state();
    std::lock_guard<std::mutex> lk(s.mu);
    // Never underflow: a defensive reset after a partial teardown must not wrap.
    s.staging_now = (s.staging_now >= bytes) ? (s.staging_now - bytes) : 0;
}

XDNA_INTERNAL void xdna_staging_replace(uint64_t old_bytes, uint64_t new_bytes) noexcept {
    StatsState & s = stats_state();
    std::lock_guard<std::mutex> lk(s.mu);
    // Model the transient overlap: the new BO is allocated before the old one is
    // released, so now rises by new_bytes (capturing the high-water mark) before
    // old_bytes is subtracted. Even replace(N, N) therefore sees the 2*N peak.
    s.staging_now += new_bytes;
    if (s.staging_now > s.staging_peak) {
        s.staging_peak = s.staging_now;
    }
    s.staging_now = (s.staging_now >= old_bytes) ? (s.staging_now - old_bytes) : 0;
}

XDNA_INTERNAL void xdna_staging_snapshot(uint64_t & now, uint64_t & peak) noexcept {
    StatsState & s = stats_state();
    std::lock_guard<std::mutex> lk(s.mu);
    now  = s.staging_now;
    peak = s.staging_peak;
}

void xdna_stats_init() noexcept {
    with_stats([](StatsState &) {});
}

void xdna_stats_record_t1(const XdnaT1OpRecord & rec) noexcept {
    with_stats([&](StatsState & s) {
        StatsShape & sh = s.per_shape[std::string(rec.dtype) + "_n" + std::to_string(rec.n) + "_k" + std::to_string(rec.k)];
        for (StatsShape * t : { &s.total, &sh }) {
            t->dispatches += 1;
            t->slices     += rec.slices;
            t->flops      += rec.flops;
            t->ns         += rec.wall_ns;
        }
        s.kernel_ns += rec.kernel_ns;
        ++s.generation;
    });
}

void xdna_stats_record_fallback(bool no_bundle, uint64_t count) noexcept {
    if (count == 0) {
        return;
    }
    with_stats([&](StatsState & s) {
        (no_bundle ? s.fallback_no_bundle : s.fallback_other) += count;
        ++s.generation;
    });
}

void xdna_stats_record_hw_fault() noexcept {
    with_stats([](StatsState & s) {
        ++s.hw_faults;
        ++s.generation;
    });
}

void xdna_stats_set_v2_mode(const char * mode) noexcept {
    if (!mode || !mode[0]) {
        return;
    }
    with_stats([mode](StatsState & s) {
        s.v2.mode = mode;
        ++s.generation;
    });
}

namespace {

const char * v2_stats_dtype_tag(ggml_type t) noexcept {
    switch (t) {
        case GGML_TYPE_Q4_K: return "q4k";
        case GGML_TYPE_Q5_K: return "q5k";
        case GGML_TYPE_Q6_K: return "q6k";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_F16:  return "f16";
        default:             return ggml_type_name(t);
    }
}

void xdna_stats_record_v2_wave(
    const xdna::v2::WavePlan & plan,
    const xdna::v2::WaveStats & wstats,
    xdna::v2::WaveResult wres) noexcept {
    with_stats([&](StatsState & s) {
        ++s.v2.waves;
        s.v2.co_tasks        += wstats.co_tasks;
        s.v2.co_rerouted     += wstats.co_rerouted;
        s.v2.co_recovered    += wstats.co_recovered;
        s.v2.co_join_wait_ns += wstats.co_join_wait_ns;
        s.v2.wall_ns         += wstats.wall_ns;
        if (wres == xdna::v2::WaveResult::OK &&
            wstats.co_tasks > 0 &&
            wstats.co_recovered == 0 &&
            !plan.co.empty()) {
            const size_t n_done = std::min<size_t>(wstats.co_tasks, plan.co.size());
            uint64_t total_rows = 0;
            for (size_t k = 0; k < n_done; ++k) {
                const auto & t = plan.co[k];
                if (t.m_end > t.m_begin) {
                    total_rows += static_cast<uint64_t>(t.m_end - t.m_begin);
                }
            }
            for (size_t k = 0; k < n_done; ++k) {
                const auto & t = plan.co[k];
                if (!t.node || !t.node->src[0] || t.m_end <= t.m_begin) {
                    continue;
                }
                const uint64_t rows = static_cast<uint64_t>(t.m_end - t.m_begin);
                const char * dtype = v2_stats_dtype_tag(t.node->src[0]->type);
                const std::string key = std::string(dtype ? dtype : "unknown") +
                    "_n" + std::to_string(t.node->src[0]->ne[1]) +
                    "_k" + std::to_string(t.node->src[0]->ne[0]);
                StatsV2Shape & sh = s.v2.per_shape[key];
                sh.co_rows += rows;
                if (total_rows > 0) {
                    sh.co_ns += (wstats.wall_ns * rows) / total_rows;
                }
            }
        }
        ++s.generation;
    });
}

} // namespace

void xdna_stats_dump() noexcept {
    try {
        StatsState & s = stats_state();
        std::lock_guard<std::mutex> lk(s.mu);
        if (!s.cfg.telemetry_enabled() || s.generation == s.dumped) {
            return;
        }
        s.dumped = s.generation;

        const uint64_t us        = s.total.ns / 1000;
        const uint64_t kernel_us = s.kernel_ns / 1000;
        if (s.cfg.stats) {
            std::fprintf(stderr,
                "[ggml-xdna] stats: profile=%s fast_math=%d npu_t1_dispatches=%llu npu_t1_slices=%llu "
                "npu_t1_flops=%llu npu_t1_us=%llu npu_t1_kernel_us=%llu (%.1f GFLOPS wall, %.1f GFLOPS kernel) "
                "cpu_fallbacks_no_bundle=%llu cpu_fallbacks_other=%llu hw_faults=%llu shapes=%zu\n",
                s.cfg.profile.c_str(), s.cfg.fast_math ? 1 : 0,
                (unsigned long long) s.total.dispatches, (unsigned long long) s.total.slices,
                (unsigned long long) s.total.flops, (unsigned long long) us, (unsigned long long) kernel_us,
                s.total.ns  ? double(s.total.flops) / double(s.total.ns)  : 0.0,
                s.kernel_ns ? double(s.total.flops) / double(s.kernel_ns) : 0.0,
                (unsigned long long) s.fallback_no_bundle, (unsigned long long) s.fallback_other,
                (unsigned long long) s.hw_faults, s.per_shape.size());
        }
        if (s.cfg.stats_out.empty()) {
            return;
        }
        std::ostringstream j;
        j.imbue(std::locale::classic());
        // v1.0.3 byte-identical output unless co-execution was enabled (I6).
        const bool v2_on      = (s.v2.mode != "off");
        const bool staging_on = v2_on || staging_stats_env_on();
        j << "{\n"
          << "  \"schema\": \"ggml-xdna-stats-v1\",\n"
          << "  \"profile\": \"" << json_escape(s.cfg.profile) << "\",\n"
          << "  \"fast_math\": " << (s.cfg.fast_math ? "true" : "false") << ",\n"
          << "  \"accel_mode\": " << (s.accel_mode ? "true" : "false") << ",\n"
          << "  \"npu_t1_dispatches\": " << s.total.dispatches << ",\n"
          << "  \"npu_t1_slices\": " << s.total.slices << ",\n"
          << "  \"npu_t1_flops\": " << s.total.flops << ",\n"
          << "  \"npu_t1_us\": " << us << ",\n"
          << "  \"npu_t1_kernel_us\": " << kernel_us << ",\n"
          << "  \"cpu_fallbacks_no_bundle\": " << s.fallback_no_bundle << ",\n"
          << "  \"cpu_fallbacks_other\": " << s.fallback_other << ",\n"
          << "  \"hw_faults\": " << s.hw_faults << ",\n";
        if (staging_on) {
            // V3-D4/D5 counters share the staging gate: the default document stays v1.0.3.
            const XdnaBackendCounters & bc = xdna_counters();
            const auto ld = [](const std::atomic<uint64_t> & a) { return a.load(std::memory_order_relaxed); };
            j << "  \"staging_bytes_now\": " << s.staging_now << ",\n"
              << "  \"staging_bytes_peak\": " << s.staging_peak << ",\n"
              << "  \"t1_ctx_evictions\": " << ld(bc.t1_ctx_evictions) << ",\n"
              << "  \"t1_evict_all_calls\": " << ld(bc.t1_evict_all_calls) << ",\n"
              << "  \"t1_xclbin_registrations\": " << ld(bc.t1_xclbin_registrations) << ",\n"
              << "  \"t1_scan_calls\": " << ld(bc.t1_scan_calls) << ",\n"
              << "  \"t2_seq_hits\": " << ld(bc.t2_seq_hits) << ",\n"
              << "  \"t2_seq_misses\": " << ld(bc.t2_seq_misses) << ",\n"
              << "  \"t2_stream_hits\": " << ld(bc.t2_stream_hits) << ",\n"
              << "  \"t2_stream_misses\": " << ld(bc.t2_stream_misses) << ",\n"
              << "  \"t2_inst_sync_skips\": " << ld(bc.t2_inst_sync_skips) << ",\n";
        }
        j << "  \"per_shape\": {";
        const char * sep = "";
        for (const auto & kv : s.per_shape) {
            j << sep << "\n    \"" << kv.first << "\": {\"dispatches\": " << kv.second.dispatches
              << ", \"slices\": " << kv.second.slices << ", \"flops\": " << kv.second.flops
              << ", \"us\": " << kv.second.ns / 1000 << "}";
            sep = ",";
        }
        // v1.0.3 byte-identical output unless co-execution was enabled (I6).
        if (!v2_on) {
            j << (s.per_shape.empty() ? "}\n" : "\n  }\n") << "}\n";
        } else {
        j << (s.per_shape.empty() ? "},\n" : "\n  },\n");
        j << "  \"v2_coexec\": {\n"
          << "    \"mode\": \"" << json_escape(s.v2.mode) << "\",\n"
          << "    \"waves\": " << s.v2.waves << ",\n"
          << "    \"co_tasks\": " << s.v2.co_tasks << ",\n"
          << "    \"co_rerouted\": " << s.v2.co_rerouted << ",\n"
          << "    \"co_recovered\": " << s.v2.co_recovered << ",\n"
          << "    \"co_join_wait_us\": " << (s.v2.co_join_wait_ns / 1000) << ",\n"
          << "    \"wall_us\": " << (s.v2.wall_ns / 1000) << ",\n"
          << "    \"per_shape\": {";
        const char * v2_sep = "";
        for (const auto & kv : s.v2.per_shape) {
            j << v2_sep << "\n      \"" << kv.first << "\": {\"co_rows\": " << kv.second.co_rows
              << ", \"co_us\": " << (kv.second.co_ns / 1000) << "}";
            v2_sep = ",";
        }
        j << (s.v2.per_shape.empty() ? "}\n" : "\n    }\n")
          << "  }\n"
          << "}\n";
        }

        const std::string tmp = s.cfg.stats_out + ".tmp." + std::to_string(static_cast<long>(::getpid()));
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            f << j.str();
            f.flush();
            if (!f) {
                std::fprintf(stderr, "[ggml-xdna] stats: cannot write %s\n", s.cfg.stats_out.c_str());
                std::remove(tmp.c_str());
                return;
            }
        }
        if (std::rename(tmp.c_str(), s.cfg.stats_out.c_str()) != 0) {
            std::fprintf(stderr, "[ggml-xdna] stats: cannot rename to %s\n", s.cfg.stats_out.c_str());
            std::remove(tmp.c_str());
        }
    } catch (...) {
    }
}

namespace {

bool is_fault_injected() noexcept {
    if (XdnaConfig::get().inject_fault) {
        return true;
    }
    const char * env = std::getenv("GGML_XDNA_INJECT_FAULT");
    if (!env || env[0] == '\0') {
        return false;
    }
    std::string s(env);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "1" || s == "true" || s == "yes" || s == "on";
}

bool recompute_single_node_on_cpu(struct ggml_tensor * dst, ggml_backend_t hax_cpu_backend) noexcept {
    if (!dst || !hax_cpu_backend) {
        return false;
    }
    try {
#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
        XdnaCpuIdPatcher patcher;
        // This is a single node, so every tensor it reads is already final. A node
        // whose ids cannot be bounded must fail rather than reach the CPU raw.
        if (!patcher.prepare(dst)) {
            return false;
        }
        struct ggml_tensor * nodes[1] = { patcher.node() };
#else
        struct ggml_tensor * nodes[1] = { dst };
#endif

        // Without an out-of-range id this is the plain single-node CPU recompute;
        // with one, the CPU sees a substituted row and the skipped rows are zeroed.
        struct ggml_cgraph cgraph = {};
        cgraph.size    = 1;
        cgraph.n_nodes = 1;
        cgraph.nodes   = nodes;
        cgraph.order   = GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT;

        const int32_t saved_flags = dst->flags;
        dst->flags |= GGML_TENSOR_FLAG_COMPUTE;
        // Restore on every path: graph_compute reaches the CPU backend through C
        // entry points that may throw, and a leaked COMPUTE flag would make later
        // graphs treat this tensor as a node to recompute.
        struct FlagGuard {
            struct ggml_tensor * t;
            int32_t              flags;
            ~FlagGuard() { t->flags = flags; }
        } guard{ dst, saved_flags };
        const enum ggml_status st = ggml_backend_graph_compute(hax_cpu_backend, &cgraph);
        if (st != GGML_STATUS_SUCCESS) {
            return false;
        }
#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
        patcher.zero_skipped_rows();
#endif
        return true;
    } catch (...) {
        return false;
    }
}

std::vector<std::string> candidate_xclbin_names(ggml_type wtype) {
    switch (wtype) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
            return { "xgemm_bf16.xclbin" };
        case GGML_TYPE_Q4_K:
            return { "xgemm_q4k.xclbin", "xgemm_q4k_q6k.xclbin" };
        case GGML_TYPE_Q6_K:
            return { "xgemm_q6k.xclbin", "xgemm_q4k_q6k.xclbin" };
        case GGML_TYPE_Q8_0:
            return { "xgemm_q80.xclbin" };
        case GGML_TYPE_Q4_0:
            return { "xgemm_q40.xclbin" };
        case GGML_TYPE_Q5_K:
            return { "xgemm_q5k.xclbin" };
        default:
            return {};
    }
}

bool file_readable(const std::string & path) noexcept {
    return !path.empty() && ::access(path.c_str(), R_OK) == 0;
}

std::string resolve_fa_artifact_path(const std::string & filename) {
    const auto & cfg = XdnaConfig::get();
    std::vector<std::string> candidates;
    if (!cfg.xclbin_dir.empty()) {
        candidates.push_back(cfg.xclbin_dir + "/" + filename);
    }
    if (!cfg.cache_dir.empty()) {
        candidates.push_back(cfg.cache_dir + "/kernels/" + filename);
        candidates.push_back(cfg.cache_dir + "/" + filename);
        candidates.push_back(cfg.cache_dir + "/aie2p/" + filename);
    }
    for (const auto & p : candidates) {
        if (file_readable(p)) {
            return p;
        }
    }
    return {};
}

int64_t compute_dispatch_timeout_ms(
    const XdnaDeviceContext * dev_ctx,
    size_t                    m_padded,
    size_t                    n_padded,
    size_t                    k) noexcept {
    const double flops = 2.0 * static_cast<double>(m_padded) * static_cast<double>(n_padded) * static_cast<double>(k);
    // Conservative 1 TOP/s lower bound -> predicted_ms >= 1 ms
    const int64_t predicted_ms = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(flops / 1e9)));
    const int64_t max_tdr = dev_ctx
        ? std::max<int64_t>(XDNA_MIN_TIMEOUT_MS, static_cast<int64_t>(dev_ctx->tdr_timeout_ms) - 100)
        : 2400;
    return std::clamp<int64_t>(std::max<int64_t>(XDNA_MIN_TIMEOUT_MS, 10 * predicted_ms), XDNA_MIN_TIMEOUT_MS, max_tdr);
}

int64_t compute_timeout_from_flops(
    const XdnaDeviceContext * dev_ctx,
    double                    total_flops) noexcept {
    const int64_t predicted_ms = std::max<int64_t>(1, static_cast<int64_t>(std::ceil(total_flops / 1e9)));
    const int64_t max_tdr = dev_ctx
        ? std::max<int64_t>(XDNA_MIN_TIMEOUT_MS, static_cast<int64_t>(dev_ctx->tdr_timeout_ms) - 100)
        : 2400;
    return std::clamp<int64_t>(std::max<int64_t>(XDNA_MIN_TIMEOUT_MS, 10 * predicted_ms), XDNA_MIN_TIMEOUT_MS, max_tdr);
}

// Hybrid XGEMM-L (256) + XGEMM-S (64/32) M-tail decomposition (R-5):
// Bounds M-padding waste to < 64 rows while keeping per-invocation ring footprint bounded.
struct MSlice {
    int64_t m_offset = 0;
    int64_t m_real   = 0;
    size_t  m_padded = 0;
};

std::vector<MSlice> build_m_slices(int64_t M_real) {
    std::vector<MSlice> slices;
    if (M_real <= 0) {
        return slices;
    }
    if (M_real <= 64) {
        slices.push_back({ 0, M_real, xdna_pad_m(static_cast<size_t>(M_real)) });
        return slices;
    }
    constexpr int64_t kMacroM = static_cast<int64_t>(XDNA_ARRAY_ROWS * XDNA_TILE_M); // 256
    int64_t off = 0;
    while (M_real - off >= kMacroM) {
        slices.push_back({ off, kMacroM, static_cast<size_t>(kMacroM) });
        off += kMacroM;
    }
    const int64_t rem = M_real - off;
    if (rem > 0) {
        slices.push_back({ off, rem, xdna_pad_m(static_cast<size_t>(rem)) });
    }
    return slices;
}

struct KChunk {
    int64_t k_offset     = 0;
    int64_t k_len        = 0;
    bool    accumulate_c = false;
};

std::vector<KChunk> build_k_chunks(int64_t K) {
    std::vector<KChunk> chunks;
    if (K <= 0) {
        return chunks;
    }
    constexpr int64_t kLimit = static_cast<int64_t>(XDNA_APR_K_CHUNK);
    if (K <= kLimit) {
        chunks.push_back({ 0, K, false });
        return chunks;
    }
    int64_t off = 0;
    while (off < K) {
        const int64_t len = std::min<int64_t>(kLimit, K - off);
        chunks.push_back({ off, len, (off > 0) });
        off += len;
    }
    return chunks;
}

bool compute_q6k_coalesce_2r(ggml_type wtype, int64_t k_len) noexcept {
    return wtype == GGML_TYPE_Q6_K &&
           k_len <= static_cast<int64_t>(XDNA_APR_K_CHUNK) &&
           ((k_len / 256) % 2 != 0);
}

// ============================================================================
// T1: precompiled IRON bundles  <dir>/<dtype>_m<M_tile>_n<N>_k<K>[_fm].{xclbin,insts.bin}
// ============================================================================
namespace fs = std::filesystem;

constexpr int64_t   XDNA_T1_M_TILES[]      = { 1024, 512, 256, 128, 64, 32 };
constexpr int64_t   XDNA_T1_RUN_COST_ROWS  = 160; // per-run overhead, in padded-row equivalents
constexpr int64_t   XDNA_T1_MIN_TIMEOUT_MS = 500; // cold context / clock ramp must not look like a hang
// Live T1 hw_contexts (LRU). Krackan 1 (AIE2P) exposes 16 hw_context slots; 14 keeps every
// T1-eligible (dtype, N, K) of Qwen3.5-9B (8 bundled + unbundled SSM N=32) and Qwen3.8-27B
// (11 bundled + unbundled SSM N=48) resident, so a full forward pass never re-registers an
// xclbin (~180 ms each). Each (shape, m_tile, _fm variant) is its own xclbin/context, so this
// assumes one m_tile per shape (fixed ubatch); varying M can select a second tile and bring
// LRU pressure back. T1-only budget: FA / T2 xclbins live in `xclbins` outside t1_lru, so
// 14 + FA can still hit the slot limit -- t1_kernel()'s evict-all-and-retry is the backstop.
constexpr size_t    XDNA_T1_MAX_HW_CTX     = 14;
constexpr uintmax_t XDNA_T1_MAX_INST_BYTES = 64ull * 1024 * 1024;

struct T1Bundle {
    int         variant = 0; // 0 = preferred (_fm iff fast_math), 1 = fallback
    int64_t     m_tile  = 0;
    std::string xclbin;
    std::string insts;
};

struct T1Insts {
    bool                   ok = false;
    std::vector<uint32_t>  words;
    XdnaBdValidationResult val;
};

bool t1_active(const XdnaConfig & cfg) noexcept {
    return cfg.accel_mode && cfg.t1.profile != "off";
}

const char * t1_dtype_tag(ggml_type t) noexcept {
    switch (t) {
        case GGML_TYPE_Q4_K: return "q4k";
        case GGML_TYPE_Q5_K: return "q5k";
        case GGML_TYPE_Q6_K: return "q6k";
        case GGML_TYPE_BF16: return "bf16";
        case GGML_TYPE_F16:  return "f16";
        default:             return nullptr;
    }
}

std::vector<fs::path> t1_search_dirs(const XdnaConfig & cfg) {
    std::vector<fs::path> dirs;
    auto add = [&](const fs::path & d) {
        if (!d.empty() && std::find(dirs.begin(), dirs.end(), d) == dirs.end()) {
            dirs.push_back(d);
        }
    };
    const bool is_auto = cfg.t1.profile == "auto";
    add(cfg.t1.profile_dir);
    if (!cfg.cache_dir.empty()) {
        const fs::path root = fs::path(cfg.cache_dir) / "profiles";
        if (!is_auto) {
            add(root / cfg.t1.profile);
        }
        add(root / "shared");
        add(root / "auto");
        if (is_auto) {
            std::vector<fs::path> subs;
            std::error_code ec;
            for (fs::directory_iterator it(root, ec), end; !ec && it != end; it.increment(ec)) {
                std::error_code dec;
                if (it->is_directory(dec)) {
                    subs.push_back(it->path());
                }
            }
            std::sort(subs.begin(), subs.end());
            for (const fs::path & d : subs) {
                add(d);
            }
        }
    }
    return dirs;
}

// All bundles for (dtype, N, K). The preferred variant is searched through every directory
// before the fallback one; within a variant and M_tile, directory order is the priority.
std::vector<T1Bundle> t1_scan_bundles(const XdnaConfig & cfg, const char * dtype, int64_t N, int64_t K) {
    xdna_counters().t1_scan_calls.fetch_add(1, std::memory_order_relaxed);
    std::vector<T1Bundle> out;
    const std::vector<fs::path> dirs = t1_search_dirs(cfg);
    const char * variants[2] = { cfg.t1.fast_math ? "_fm" : "", cfg.t1.fast_math ? "" : "_fm" };
    for (int v = 0; v < 2; ++v) {
        for (const int64_t m : XDNA_T1_M_TILES) {
            const std::string stem = std::string(dtype) + "_m" + std::to_string(m) + "_n" + std::to_string(N) +
                                     "_k" + std::to_string(K) + variants[v];
            for (const fs::path & d : dirs) {
                const std::string base = (d / stem).string();
                if (file_readable(base + ".xclbin") && file_readable(base + ".insts.bin")) {
                    out.push_back({ v, m, base + ".xclbin", base + ".insts.bin" });
                }
            }
        }
    }
    return out;
}

// Cache key for one (config, dtype, N, K) bundle lookup. Shared by t1_index and the shape-gate
// cache, so both are invalidated by the same config fields. Every field is written as "<len>:<bytes>",
// so a path or profile name that contains any byte (including '|') cannot shift a field boundary
// and make two different tuples produce the same key.
void t1_index_key(std::string & key, const XdnaConfig & cfg, const char * dtype, int64_t N, int64_t K) {
    auto put = [&key](std::string_view v) {
        key.append(std::to_string(v.size())).append(1, ':').append(v.data(), v.size());
    };
    key.clear();
    put(cfg.cache_dir);
    put(cfg.t1.profile_dir);
    put(cfg.t1.profile);
    put(cfg.t1.fast_math ? std::string_view("1") : std::string_view("0"));
    put(std::string_view(dtype));
    put(std::to_string(N));
    put(std::to_string(K));
}

// Negative bundle answers (no bundle for a key) are re-scanned once older than this, so bundles
// installed while the process runs are picked up. GGML_XDNA_GATE_NEG_TTL_MS: 0 = never cache a
// negative. Unset, unparsable, or out of range (strtoll overflow) -> 10 s. Values above 1 h are
// capped at 1 h. Read once per engine.
std::chrono::milliseconds t1_neg_ttl_from_env() {
    constexpr long long DEFAULT_MS = 10000;
    constexpr long long MAX_MS     = 60LL * 60 * 1000;
    const char * env = std::getenv("GGML_XDNA_GATE_NEG_TTL_MS");
    if (!env || !*env) {
        return std::chrono::milliseconds(DEFAULT_MS);
    }
    char * end = nullptr;
    errno = 0;
    const long long v = std::strtoll(env, &end, 10);
    if (errno == ERANGE || end == env || *end != '\0' || v < 0) {
        return std::chrono::milliseconds(DEFAULT_MS);
    }
    return std::chrono::milliseconds(std::min(v, MAX_MS));
}

// A cached negative answer taken at `at` is stale once it is at least `ttl` old (ttl 0: always).
bool t1_neg_stale(std::chrono::steady_clock::time_point at, std::chrono::steady_clock::time_point now,
                  std::chrono::milliseconds ttl) noexcept {
    return now - at >= ttl;
}

// Cheapest tiling first: padded rows + per-run overhead, penalising a tile larger than M.
int64_t t1_tiling_cost(int64_t M, int64_t m_tile) noexcept {
    const int64_t runs = (M + m_tile - 1) / m_tile;
    return runs * (m_tile + XDNA_T1_RUN_COST_ROWS) + std::max<int64_t>(0, m_tile - M);
}

bool tensors_may_alias(const struct ggml_tensor * a, const struct ggml_tensor * b) noexcept {
    if (!a || !b) {
        return false;
    }
    if (a == b || a->view_src == b || b->view_src == a) {
        return true;
    }
    if (a->view_src && b->view_src && a->view_src == b->view_src) {
        return true;
    }
    if (!a->data || !b->data) {
        return false;
    }
    const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b->data);
    const size_t    a_sz = ggml_nbytes(a);
    const size_t    b_sz = ggml_nbytes(b);
    if (a_sz == 0 || b_sz == 0) {
        return a_lo == b_lo;
    }
    const uintptr_t a_hi = a_lo + a_sz;
    const uintptr_t b_hi = b_lo + b_sz;
    return a_lo < b_hi && b_lo < a_hi;
}

#if defined(GGML_XDNA_HAS_XRT)
struct Src1StageKey {
    const void * data     = nullptr;
    ggml_type    type     = GGML_TYPE_F32;
    int64_t      k_offset = 0;
    int64_t      k_len    = 0;
    int64_t      m_offset = 0;
    int64_t      m_real   = 0;
    size_t       m_padded = 0;
    int64_t      b0       = 0;
    int64_t      b1       = 0;
    size_t       nb0      = 0;
    size_t       nb1      = 0;
    size_t       nb2      = 0;
    size_t       nb3      = 0;
    int          grp_a    = -1;

    bool operator==(const Src1StageKey & o) const noexcept {
        return data == o.data && type == o.type &&
               k_offset == o.k_offset && k_len == o.k_len &&
               m_offset == o.m_offset && m_real == o.m_real &&
               m_padded == o.m_padded && b0 == o.b0 && b1 == o.b1 &&
               nb0 == o.nb0 && nb1 == o.nb1 && nb2 == o.nb2 && nb3 == o.nb3 &&
               grp_a == o.grp_a;
    }
};

struct XdnaAStageSlot {
    xrt::bo    bo;
    uint16_t * ptr = nullptr;
    size_t     cap = 0;
    int        grp = -1;

    // WP-M2: bytes this slot currently holds (0 when reset).
    size_t staging_bytes() const noexcept { return cap; }

    void reset() noexcept {
        if (cap != 0) {
            xdna_staging_sub(cap);
        }
        ptr = nullptr;
        cap = 0;
        grp = -1;
        bo  = xrt::bo();
    }

    void ensure(const xrt::device & dev, int req_grp, size_t need_bytes) {
        if (need_bytes > 0 && (need_bytes > cap || req_grp != grp)) {
            const size_t alloc_sz = std::max<size_t>(need_bytes, 4096);
            const size_t old_cap  = cap;
            xrt::bo new_bo(dev, alloc_sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(req_grp));
            // Account for the transient coexistence of the new and old BOs.
            xdna_staging_add(alloc_sz);
            uint16_t * new_ptr = nullptr;
            try {
                new_ptr = new_bo.map<uint16_t *>();
            } catch (...) {
                // Construction succeeded but mapping failed: new_bo unwinds and the
                // previous bo/cap/ptr/grp stay intact, so roll back the counter.
                xdna_staging_sub(alloc_sz);
                throw;
            }
            bo  = std::move(new_bo); // releases the old BO
            ptr = new_ptr;
            cap = alloc_sz;
            grp = req_grp;
            if (old_cap != 0) {
                xdna_staging_sub(old_cap);
            }
        }
    }
};

struct XdnaStageRing {
    xrt::bo    bo_a;
    xrt::bo    bo_b;
    xrt::bo    bo_c;
    xrt::bo    bo_inst;
    uint16_t * ptr_a    = nullptr;
    uint8_t *  ptr_b    = nullptr;
    float *    ptr_c    = nullptr;
    uint32_t * ptr_inst = nullptr;
    size_t     cap_a    = 0;
    size_t     cap_b    = 0;
    size_t     cap_c    = 0;
    size_t     cap_inst = 0;
    int        grp_a    = -1;
    int        grp_b    = -1;
    int        grp_c    = -1;
    int        grp_inst = -1;
    // Path of the T1 .insts.bin whose words are currently synced into bo_inst; empty when
    // bo_inst holds anything else (T2 / FA streams) or is fresh. Cleared by reset(), by a
    // bo_inst reallocation in ensure(), and by every non-T1 writer of ptr_inst.
    std::string last_t1_insts_path;
    // V3-D5: id of the patched T2 stream currently synced into bo_inst (0 = none/unknown). Same
    // rules as last_t1_insts_path; both are cleared together by invalidate_inst_tag().
    uint64_t    last_t2_stream_id = 0;

    // Call before ANY write to ptr_inst/bo_inst that is not xdna_t2_install(): the tags no
    // longer describe the BO contents.
    void invalidate_inst_tag() noexcept {
        last_t1_insts_path.clear();
        last_t2_stream_id = 0;
    }

    // WP-M2: bytes currently held across the activation, weight, output and
    // instruction BOs of this ring (0 when reset).
    size_t staging_bytes() const noexcept {
        return cap_a + cap_b + cap_c + cap_inst;
    }

    void reset() noexcept {
        if (const size_t bytes = staging_bytes(); bytes != 0) {
            xdna_staging_sub(bytes);
        }
        invalidate_inst_tag();
        ptr_a    = nullptr;
        ptr_b    = nullptr;
        ptr_c    = nullptr;
        ptr_inst = nullptr;
        cap_a    = 0;
        cap_b    = 0;
        cap_c    = 0;
        cap_inst = 0;
        grp_a    = -1;
        grp_b    = -1;
        grp_c    = -1;
        grp_inst = -1;
        bo_a     = xrt::bo();
        bo_b     = xrt::bo();
        bo_c     = xrt::bo();
        bo_inst  = xrt::bo();
    }

    void ensure(
        const xrt::device & dev,
        const xrt::kernel & krnl,
        size_t              need_a,
        size_t              need_b,
        size_t              need_c,
        size_t              need_inst) {
        // Query memory group IDs dynamically from the kernel (never hardcode group IDs)
        const int req_grp_inst = krnl.group_id(1);
        const int req_grp_a    = krnl.group_id(3);
        const int req_grp_b    = krnl.group_id(4);
        const int req_grp_c    = krnl.group_id(5);

        if (need_inst > 0 && (need_inst > cap_inst || req_grp_inst != grp_inst)) {
            const size_t alloc_sz = std::max<size_t>(need_inst, 4096);
            const size_t old_cap  = cap_inst;
            xrt::bo new_bo;
            try {
                new_bo = xrt::bo(dev, alloc_sz, xrt::bo::flags::cacheable, static_cast<xrt::memory_group>(req_grp_inst));
            } catch (...) {
                new_bo = xrt::bo(dev, alloc_sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(req_grp_inst));
            }
            // Account for the transient coexistence of the new and old BOs.
            xdna_staging_add(alloc_sz);
            uint32_t * new_ptr = nullptr;
            try {
                new_ptr = new_bo.map<uint32_t *>();
            } catch (...) {
                // Construction succeeded but mapping failed: new_bo unwinds and the
                // previous bo_inst/cap_inst/ptr_inst/grp_inst stay intact, so roll
                // back the counter.
                xdna_staging_sub(alloc_sz);
                throw;
            }
            bo_inst  = std::move(new_bo); // releases the old BO
            ptr_inst = new_ptr;
            cap_inst = alloc_sz;
            grp_inst = req_grp_inst;
            invalidate_inst_tag();
            if (old_cap != 0) {
                xdna_staging_sub(old_cap);
            }
        }

        if (need_a > 0 && (need_a > cap_a || req_grp_a != grp_a)) {
            const size_t alloc_sz = std::max<size_t>(need_a, 4096);
            const size_t old_cap  = cap_a;
            xrt::bo new_bo(dev, alloc_sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(req_grp_a));
            // Account for the transient coexistence of the new and old BOs.
            xdna_staging_add(alloc_sz);
            uint16_t * new_ptr = nullptr;
            try {
                new_ptr = new_bo.map<uint16_t *>();
            } catch (...) {
                xdna_staging_sub(alloc_sz);
                throw;
            }
            bo_a  = std::move(new_bo); // releases the old BO
            ptr_a = new_ptr;
            cap_a = alloc_sz;
            grp_a = req_grp_a;
            if (old_cap != 0) {
                xdna_staging_sub(old_cap);
            }
        }

        if (need_b > 0 && (need_b > cap_b || req_grp_b != grp_b)) {
            const size_t alloc_sz = std::max<size_t>(need_b, 4096);
            const size_t old_cap  = cap_b;
            xrt::bo new_bo(dev, alloc_sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(req_grp_b));
            // Account for the transient coexistence of the new and old BOs.
            xdna_staging_add(alloc_sz);
            uint8_t * new_ptr = nullptr;
            try {
                new_ptr = new_bo.map<uint8_t *>();
            } catch (...) {
                xdna_staging_sub(alloc_sz);
                throw;
            }
            bo_b  = std::move(new_bo); // releases the old BO
            ptr_b = new_ptr;
            cap_b = alloc_sz;
            grp_b = req_grp_b;
            if (old_cap != 0) {
                xdna_staging_sub(old_cap);
            }
        }

        if (need_c > 0 && (need_c > cap_c || req_grp_c != grp_c)) {
            const size_t alloc_sz = std::max<size_t>(need_c, 4096);
            const size_t old_cap  = cap_c;
            xrt::bo new_bo(dev, alloc_sz, xrt::bo::flags::host_only, static_cast<xrt::memory_group>(req_grp_c));
            // Account for the transient coexistence of the new and old BOs.
            xdna_staging_add(alloc_sz);
            float * new_ptr = nullptr;
            try {
                new_ptr = new_bo.map<float *>();
            } catch (...) {
                xdna_staging_sub(alloc_sz);
                throw;
            }
            bo_c  = std::move(new_bo); // releases the old BO
            ptr_c = new_ptr;
            cap_c = alloc_sz;
            grp_c = req_grp_c;
            if (old_cap != 0) {
                xdna_staging_sub(old_cap);
            }
        }
    }
};

struct LoadedXclbin {
    xrt::xclbin                                   xclbin;
    xrt::uuid                                     uuid;
    xrt::hw_context                               hw_ctx;
    std::unordered_map<std::string, xrt::kernel>  kernels;
    std::string                                   t1_kname; // resolved T1 kernel name (empty: not opened by T1)
};

void stage_weight_b_subrange(
    const struct ggml_tensor * src0,
    XdnaBufferContext *        w_ctx,
    size_t                     weight_base_offset,
    size_t                     batch_w_off,
    int64_t                    N_real,
    int64_t                    K_total,
    int64_t                    k_offset,
    int64_t                    k_len,
    size_t                     expected_b_bytes,
    uint8_t *                  dst_b) {
    const uint8_t * base_src = nullptr;
    if (src0->data != nullptr) {
        base_src = static_cast<const uint8_t *>(src0->data) + batch_w_off;
    } else if (w_ctx && w_ctx->base_ptr != nullptr) {
        base_src = static_cast<const uint8_t *>(w_ctx->base_ptr) + weight_base_offset + batch_w_off;
    } else {
        throw std::runtime_error("src0->data is null for weight staging");
    }

    if (k_offset == 0 && k_len == K_total) {
        const size_t slice_b_bytes = static_cast<size_t>(N_real) * src0->nb[1];
        std::memcpy(dst_b, base_src, slice_b_bytes);
        if (expected_b_bytes > slice_b_bytes) {
            std::memset(dst_b + slice_b_bytes, 0, expected_b_bytes - slice_b_bytes);
        }
        return;
    }

    const int64_t blck      = ggml_blck_size(src0->type);
    const size_t  type_sz   = ggml_type_size(src0->type);
    const size_t  k_byte_off = (static_cast<size_t>(k_offset) / static_cast<size_t>(blck)) * type_sz;
    const size_t  row_chunk_bytes = (static_cast<size_t>(k_len) / static_cast<size_t>(blck)) * type_sz;
    const size_t  active_b_bytes  = static_cast<size_t>(N_real) * row_chunk_bytes;

    for (int64_t n = 0; n < N_real; ++n) {
        const uint8_t * src_row = base_src + static_cast<size_t>(n) * src0->nb[1] + k_byte_off;
        uint8_t *       dst_row = dst_b + static_cast<size_t>(n) * row_chunk_bytes;
        std::memcpy(dst_row, src_row, row_chunk_bytes);
    }
    if (expected_b_bytes > active_b_bytes) {
        std::memset(dst_b + active_b_bytes, 0, expected_b_bytes - active_b_bytes);
    }
}

void stage_fa_tensor_bf16(
    const struct ggml_tensor * t,
    uint16_t *                 dst_bf16,
    int64_t                    D,
    int64_t                    rows,
    int64_t                    rows_padded,
    int64_t                    head_idx,
    int64_t                    batch_idx) {
    const char * base = static_cast<const char *>(t->data)
                      + head_idx * static_cast<int64_t>(t->nb[2])
                      + batch_idx * static_cast<int64_t>(t->nb[3]);

    for (int64_t r = 0; r < rows; ++r) {
        const char * row = base + r * static_cast<int64_t>(t->nb[1]);
        uint16_t *   out = dst_bf16 + static_cast<size_t>(r) * static_cast<size_t>(D);
        switch (t->type) {
            case GGML_TYPE_F32:
                xdna_f32_to_bf16_row(reinterpret_cast<const float *>(row), out, static_cast<size_t>(D));
                break;
            case GGML_TYPE_F16:
                xdna_f16_to_bf16_row(reinterpret_cast<const ggml_fp16_t *>(row), out, static_cast<size_t>(D));
                break;
            case GGML_TYPE_BF16:
                std::memcpy(out, row, static_cast<size_t>(D) * sizeof(uint16_t));
                break;
            default:
                std::memset(out, 0, static_cast<size_t>(D) * sizeof(uint16_t));
                break;
        }
    }
    if (rows_padded > rows) {
        std::memset(
            dst_bf16 + static_cast<size_t>(rows) * static_cast<size_t>(D),
            0,
            static_cast<size_t>(rows_padded - rows) * static_cast<size_t>(D) * sizeof(uint16_t));
    }
}

void stage_fa_kv_interleaved_bf16(
    const struct ggml_tensor * k,
    const struct ggml_tensor * v,
    uint16_t *                 dst_kv_bf16,
    int64_t                    D,
    int64_t                    KV,
    int64_t                    Lk,
    int64_t                    head_idx,
    int64_t                    batch_idx) {
    // xfa_prefill.py expects KV layout [Lk/32, 2, 32, D] BF16:
    // per 32-key tile, 32 rows of K followed by 32 rows of V.
    constexpr int64_t kBk = 32;
    const char * k_base = static_cast<const char *>(k->data)
                        + head_idx * static_cast<int64_t>(k->nb[2])
                        + batch_idx * static_cast<int64_t>(k->nb[3]);
    const char * v_base = static_cast<const char *>(v->data)
                        + head_idx * static_cast<int64_t>(v->nb[2])
                        + batch_idx * static_cast<int64_t>(v->nb[3]);

    auto copy_row = [D](const struct ggml_tensor * t, const char * base, int64_t r, int64_t lim, uint16_t * out) {
        if (r >= lim) {
            std::memset(out, 0, static_cast<size_t>(D) * sizeof(uint16_t));
            return;
        }
        const char * row = base + r * static_cast<int64_t>(t->nb[1]);
        switch (t->type) {
            case GGML_TYPE_F32:
                xdna_f32_to_bf16_row(reinterpret_cast<const float *>(row), out, static_cast<size_t>(D));
                break;
            case GGML_TYPE_F16:
                xdna_f16_to_bf16_row(reinterpret_cast<const ggml_fp16_t *>(row), out, static_cast<size_t>(D));
                break;
            case GGML_TYPE_BF16:
                std::memcpy(out, row, static_cast<size_t>(D) * sizeof(uint16_t));
                break;
            default:
                std::memset(out, 0, static_cast<size_t>(D) * sizeof(uint16_t));
                break;
        }
    };

    const int64_t n_tiles = Lk / kBk;
    for (int64_t tile = 0; tile < n_tiles; ++tile) {
        uint16_t * k_tile = dst_kv_bf16 + static_cast<size_t>(tile) * 2u * static_cast<size_t>(kBk) * static_cast<size_t>(D);
        uint16_t * v_tile = k_tile + static_cast<size_t>(kBk) * static_cast<size_t>(D);
        for (int64_t j = 0; j < kBk; ++j) {
            const int64_t r = tile * kBk + j;
            copy_row(k, k_base, r, KV, k_tile + static_cast<size_t>(j) * static_cast<size_t>(D));
            copy_row(v, v_base, r, KV, v_tile + static_cast<size_t>(j) * static_cast<size_t>(D));
        }
    }
}

// Returns 0 for unmasked, 1 for strict causal (k > q masked out), -1 for unsupported mask.
int classify_fa_mask(const struct ggml_tensor * mask, int64_t M, int64_t KV) noexcept {
    if (mask == nullptr) {
        return 0;
    }
    if (mask->type != GGML_TYPE_F16 || !mask->data ||
        mask->ne[0] < KV || mask->ne[1] < M || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return -1;
    }
    const char * base = static_cast<const char *>(mask->data);
    for (int64_t q = 0; q < M; ++q) {
        const auto * row = reinterpret_cast<const ggml_fp16_t *>(base + q * static_cast<int64_t>(mask->nb[1]));
        for (int64_t k = 0; k < KV; ++k) {
            const float v = ggml_fp16_to_fp32(row[k]);
            if (k <= q) {
                if (v != 0.0f) {
                    return -1;
                }
            } else {
                if (!(std::isinf(v) && v < 0.0f) && v > -1e4f) {
                    return -1;
                }
            }
        }
    }
    return 1;
}

void unstage_fa_output_f32(
    const float *        src_o,
    struct ggml_tensor * dst,
    int64_t              D,
    int64_t              M_real,
    int64_t              head_idx,
    int64_t              batch_idx) noexcept {
    // ggml_flash_attn_ext output layout: [D_v, H_q, M_q, B]
    char * base = static_cast<char *>(dst->data)
                + head_idx * static_cast<int64_t>(dst->nb[1])
                + batch_idx * static_cast<int64_t>(dst->nb[3]);
    for (int64_t m = 0; m < M_real; ++m) {
        const float * srow = src_o + static_cast<size_t>(m) * static_cast<size_t>(D);
        char *        drow = base + m * static_cast<int64_t>(dst->nb[2]);
        std::memcpy(drow, srow, static_cast<size_t>(D) * sizeof(float));
    }
}
#endif

} // namespace

namespace {

// V3-D5: GGML_XDNA_T2_STREAM_CACHE=0 rebuilds, re-patches and re-validates every T2 dispatch
// (A/B escape hatch; outputs are bit-identical either way). Unset or anything else: on.
bool t2_stream_cache_enabled_from_env() noexcept {
    const char * v = std::getenv("GGML_XDNA_T2_STREAM_CACHE");
    if (!v || !v[0]) {
        return true;
    }
    std::string s(v);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return !(s == "0" || s == "false" || s == "no" || s == "off");
}

// Tells the T2 stream cache when an XDNA buffer is freed, so patched streams that name freed
// addresses do not stay resident. Lock-free callback (no engine mutex: frees can run on paths
// that already hold one). Removed before the cache is destroyed.
struct T2FreeHook {
    int token = 0;
    explicit T2FreeHook(XdnaT2StreamCache & c) {
        token = xdna::v2::buffer_free_listener_add(&T2FreeHook::on_free, &c);
    }
    ~T2FreeHook() {
        if (token > 0) {
            xdna::v2::buffer_free_listener_remove(token);
        }
    }
    T2FreeHook(const T2FreeHook &)             = delete;
    T2FreeHook & operator=(const T2FreeHook &) = delete;
    static void on_free(void * user, const void *, size_t) {
        static_cast<XdnaT2StreamCache *>(user)->note_buffer_freed();
    }
};

} // namespace

// XdnaT2StreamCache is hidden-visibility on purpose (no new exported symbols); Impl keeps its
// existing visibility, so silence the field-visibility warning for this class only.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
struct XdnaExecEngine::Impl {
    XdnaDeviceContext * dev_ctx = nullptr;
    std::mutex          mu;
    std::string         active_xclbin_path;

    // V3-D5 (guarded by mu except note_buffer_freed()): memoized, validated T2 sequences and
    // their patched streams.
    XdnaT2StreamCache t2cache;
    T2FreeHook        t2_free_hook{ t2cache };

    // Memoized xdna_build_or_load_sequence() + static BD validation. Null on failure; then
    // *err holds the reason and *rejected_by_validator says whether the BD validator said no
    // (as opposed to the sequence not being buildable at all). Hidden so its build lambda does not
    // add an exported std::function handler / typeinfo to the shared object.
    __attribute__((visibility("hidden"))) std::shared_ptr<const XdnaT2Seq> t2_sequence(
        const XdnaKernelShapeKey & key, std::string * err, bool * rejected_by_validator) {
        const XdnaConfig & cfg = XdnaConfig::get();
        std::string scope = cfg.xclbin_dir;
        scope.push_back('\x1e');
        scope += cfg.cache_dir;
        scope.push_back('\x1e');
        scope += std::to_string(dev_ctx->num_cols);
        bool vfail = false;
        auto sp = t2cache.sequence(
            scope, key,
            [&](XdnaInstSequence & out, std::string & why) {
                if (!xdna_build_or_load_sequence(*dev_ctx, key, out, &why)) {
                    return false;
                }
                const XdnaBdValidationResult val = xdna_validate_inst_stream(
                    out.words.data(), out.words.size(),
                    out.expected_a_bytes, out.expected_b_bytes, out.expected_c_bytes);
                if (!val.ok) {
                    vfail = true;
                    why   = val.error_msg;
                    return false;
                }
                return true;
            },
            err);
        if (rejected_by_validator) {
            *rejected_by_validator = vfail;
        }
        return sp;
    }

    // True when the xclbin can be loaded. A path the engine already holds needs no file check
    // (the loaded xclbin does not depend on the file any more), which drops one access(2) per
    // dispatch in steady state. Anything not yet loaded is still checked every time.
    bool xclbin_file_ok(const std::string & path) {
#if defined(GGML_XDNA_HAS_XRT)
        if (xclbins.find(path) != xclbins.end()) {
            return true;
        }
#endif
        return file_readable(path);
    }

    // T1 bundle caches (guarded by mu). Directories are scanned once per (config, shape).
    std::unordered_map<std::string, std::vector<T1Bundle>> t1_index;
    std::unordered_map<std::string, std::chrono::steady_clock::time_point> t1_index_neg_at; // empty entries only
    const std::chrono::milliseconds                        t1_neg_ttl = t1_neg_ttl_from_env();
    std::unordered_map<std::string, T1Insts>               t1_insts;
    std::unordered_set<std::string>                        t1_bad_xclbins;
    bool                                                   call_no_bundle = false; // last op: no T1 match
    // Per-call scratch reused across try_execute_t1 calls (guarded by mu) so the steady-state
    // hot path does no heap allocation for the index key or the bundle ranking.
    std::string                                            t1_key_scratch;
    std::vector<const T1Bundle *>                          t1_ranked_scratch;
    // Graph-time shape gate: has_bundle per key. Own mutex, so a gate call never waits for an op
    // that holds mu; the mutex is a leaf (nothing else is locked while it is held, and the
    // filesystem scan runs with it released).
    struct T1GateEntry {
        bool                                  has;
        std::chrono::steady_clock::time_point at; // scan time; only negatives expire
    };
    std::mutex                                             t1_gate_mu;
    std::unordered_map<std::string, T1GateEntry>           t1_gate_cache;

    // Lock order (the only nesting in this file involving these mutexes):
    //   impl_->mu  ->  t1_gate_mu   (allowed: try_execute_t1 may read the gate while holding mu)
    // t1_gate_mu is a leaf: nothing is locked while it is held. In particular t1_gate_has_bundle
    // must never take mu, because execute_mul_mat_batch calls supports_mul_mat_shape (-> the gate)
    // while holding mu. The filesystem scan runs with t1_gate_mu released.
    //
    // True when the gate has a positive (bundle found) for key. Used by try_execute_t1 to notice a
    // bundle the gate found after the execute-path index recorded a fresh negative.
    bool t1_gate_positive(const std::string & key) {
        std::lock_guard<std::mutex> lk(t1_gate_mu);
        const auto hit = t1_gate_cache.find(key);
        return hit != t1_gate_cache.end() && hit->second.has;
    }

    // True when any T1 bundle is installed for (dtype, N, K). Positives are cached for the life of
    // the engine; negatives expire after t1_neg_ttl and are re-scanned, so a bundle installed at
    // runtime is accepted once the TTL passes. Throws on scan failure, and nothing is cached then.
    bool t1_gate_has_bundle(const XdnaConfig & cfg, const char * dtype, int64_t N, int64_t K) {
        using clock = std::chrono::steady_clock;
        std::string key;
        t1_index_key(key, cfg, dtype, N, K);
        {
            std::lock_guard<std::mutex> lk(t1_gate_mu);
            const auto hit = t1_gate_cache.find(key);
            if (hit != t1_gate_cache.end() &&
                (hit->second.has || !t1_neg_stale(hit->second.at, clock::now(), t1_neg_ttl))) {
                return hit->second.has;
            }
        }
        const auto scanned_at = clock::now();
        const bool has = !t1_scan_bundles(cfg, dtype, N, K).empty();
        if (!has && t1_neg_ttl.count() == 0) {
            return false; // negatives are never cached
        }
        std::lock_guard<std::mutex> lk(t1_gate_mu);
        auto ins = t1_gate_cache.try_emplace(key, T1GateEntry{ has, scanned_at });
        if (!ins.second && !(ins.first->second.has && !has)) {
            // Keep a positive that a concurrent scan already stored; otherwise refresh the entry.
            ins.first->second = T1GateEntry{ has, scanned_at };
        }
        return ins.first->second.has;
    }

    XdnaDispatchStatus cpu_fallback(struct ggml_tensor * dst, ggml_backend_t hax_cpu_backend) noexcept {
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    // Reads and statically validates one .insts.bin once; nullptr when it is unusable.
    const T1Insts * t1_load_insts(const T1Bundle & b, size_t ea, size_t eb, size_t ec) {
        auto it = t1_insts.find(b.insts);
        if (it == t1_insts.end()) {
            T1Insts     entry;
            std::string why = "cannot read";
            std::ifstream f(b.insts, std::ios::binary | std::ios::ate);
            const std::streamoff sz = f ? std::streamoff(f.tellg()) : std::streamoff(-1);
            if (sz > 0 && sz % 4 == 0 && static_cast<uintmax_t>(sz) <= XDNA_T1_MAX_INST_BYTES) {
                entry.words.resize(static_cast<size_t>(sz) / 4);
                f.seekg(0, std::ios::beg);
                if (f.read(reinterpret_cast<char *>(entry.words.data()), sz)) {
                    entry.val = xdna_validate_inst_stream(entry.words.data(), entry.words.size(), ea, eb, ec);
                    if (!entry.val.ok) {
                        why = entry.val.error_msg;
                    } else if (!entry.val.v01) {
                        why = "not an mlir-aie v0.1 stream";
                    } else if (entry.val.s2mm_arg_mask != 0x4 || (entry.val.mm2s_arg_mask & ~0x3) != 0) {
                        why = "stream does not follow the (A, B read; C write) argument contract";
                    } else {
                        entry.ok = true;
                    }
                }
            }
            if (!entry.ok) {
                XDNA_LOG(LogLevel::WARN, "T1: ignoring bundle %s: %s", b.insts.c_str(), why.c_str());
            }
            it = t1_insts.emplace(b.insts, std::move(entry)).first;
        }
        return it->second.ok ? &it->second : nullptr;
    }

#if defined(GGML_XDNA_HAS_XRT)
    std::vector<std::string> t1_lru;                  // live T1 hw_contexts, oldest first
    bool                     t1_no_zero_copy = false; // XRT rejected a (sub-)BO over a weight buffer

    // Drops every T1 hw_context and its registration. Explicit last resort (fault recovery, or
    // the backstop of the LRU when single evictions did not free a slot). No xrt::run outlives
    // a single try_execute_t1 call, so no cached run can reference an evicted context. The
    // instruction-stream tags are cleared too: bo_inst itself is device-scoped and survives,
    // but a conservative re-sync after a fault or slot exhaustion costs one memcpy and rules
    // out reusing a stream across a recovery.
    void t1_evict_all() noexcept {
        xdna_counters().t1_evict_all_calls.fetch_add(1, std::memory_order_relaxed);
        for (const std::string & p : t1_lru) {
            xclbins.erase(p);
        }
        t1_lru.clear();
        ring.invalidate_inst_tag();
    }

    // V3-D4: releases ONE T1 context (the LRU victim). The hw_context and its kernels go, which
    // frees the device slot; the loaded xclbin and its registered uuid stay, so reopening it
    // later builds a hw_context only and does not call register_xclbin again (the same state
    // teardown_and_recreate_hw_context() already leaves behind and get_or_load_xclbin() heals).
    void t1_evict_one(const std::string & victim) noexcept {
        const auto it = xclbins.find(victim);
        if (it != xclbins.end()) {
            it->second.kernels.clear();
            it->second.hw_ctx = xrt::hw_context();
        }
        if (active_xclbin_path == victim) {
            active_xclbin_path.clear();
        }
        ring.invalidate_inst_tag();
    }

    xrt::kernel & t1_open_kernel(const std::string & path) {
        LoadedXclbin & entry = get_or_load_xclbin(path);
        if (entry.t1_kname.empty()) {
            std::string name = "MLIR_AIE";
            const auto kernels = entry.xclbin.get_kernels();
            bool found = false;
            for (const auto & k : kernels) {
                found = found || k.get_name() == name;
            }
            if (!found && !kernels.empty()) {
                name = kernels.front().get_name();
            }
            entry.t1_kname = std::move(name);
        }
        return get_or_load_kernel(path, entry.t1_kname);
    }

    xrt::kernel & t1_kernel(const std::string & path) {
        auto pos = std::find(t1_lru.begin(), t1_lru.end(), path);
        if (pos != t1_lru.end()) {
            // Hot path: resident context with its kernel already open -> no XRT calls at all.
            // teardown_and_recreate_hw_context() may have cleared `kernels` or `hw_ctx`; then
            // fall through to the LRU policy below, which recreates them.
            auto it = xclbins.find(path);
            if (it != xclbins.end() && it->second.hw_ctx && !it->second.t1_kname.empty()) {
                auto kit = it->second.kernels.find(it->second.t1_kname);
                if (kit != it->second.kernels.end()) {
                    t1_lru.erase(pos);
                    active_xclbin_path = path;
                    t1_lru.push_back(path);
                    return kit->second;
                }
            }
        }
        // Miss: the shared policy evicts only the LRU victim(s) needed (cap, or a device that is
        // out of hw_context slots) and keeps evict-all as the explicit backstop.
        xrt::kernel * opened = nullptr;
        xdna_t1_lru_acquire(
            t1_lru, path, XDNA_T1_MAX_HW_CTX,
            [&]() {
                try {
                    opened = &t1_open_kernel(path);
                } catch (...) {
                    xclbins.erase(path); // drop a half-built entry so it holds no slot
                    throw;
                }
            },
            [&](const std::string & victim) { t1_evict_one(victim); },
            [&]() { t1_evict_all(); });
        return *opened;
    }
#endif

    // Populates t1_ranked_scratch for (dst shape, M). Returns false if no bundle is available.
    bool rank_t1_bundles(
        const struct ggml_tensor * dst,
        int64_t                    M,
        bool                       record_no_bundle);

    // Returns the top-ranked T1 m_tile for (dst shape, M), or 0 when no T1 bundle applies.
    int64_t top_ranked_t1_tile(
        const struct ggml_tensor * dst,
        int64_t                    M);

    // Runs dst on a T1 bundle. Returns false when the op was not handled (no bundle, or the
    // bundle could not be set up): nothing is recorded against the R-9 latch in that case.
    // Returns true with `status` set after NPU completion or after a real hardware fault.
    bool try_execute_t1(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend,
        XdnaDispatchStatus & status);

#if defined(GGML_XDNA_HAS_XRT)
    std::unordered_map<std::string, LoadedXclbin> xclbins;
    XdnaStageRing                                 ring;
    std::vector<XdnaStageRing>                    batch_slots;
    std::vector<XdnaAStageSlot>                   a_pool;

    // Patches (cached), BD-validates (cached) and leaves `r.bo_inst` holding the stream for
    // (s, A, B, C); the bo_inst copy + sync is skipped when `r` already holds exactly that
    // stream. Throws std::runtime_error(what + validator message) when validation rejects it.
    // The caller must have called r.ensure() with room for the stream.
    std::shared_ptr<const XdnaT2Patched> t2_install_stream(
        XdnaStageRing & r, const XdnaT2Seq & s, uint64_t addr_a, uint64_t addr_b, uint64_t addr_c,
        const char * what) {
        std::string why;
        std::shared_ptr<const XdnaT2Patched> p = t2cache.patched(s, addr_a, addr_b, addr_c, &why);
        if (!p) {
            throw std::runtime_error(std::string(what) + why);
        }
        xdna_t2_install(r.last_t2_stream_id, r.last_t1_insts_path, *p,
                        [&](const uint32_t * words, size_t bytes) {
                            std::memcpy(r.ptr_inst, words, bytes);
                            r.bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, bytes, 0);
                        });
        return p;
    }

    // WP-M2: release the staging bytes still held when a backend is freed without a
    // prior teardown. The xrt::bo destructors run after this body, so read the
    // capacities now. (A user-declared destructor suppresses no needed move here:
    // Impl is heap-allocated once and never moved.)
    ~Impl() noexcept {
        uint64_t bytes = ring.staging_bytes();
        for (const auto & slot : batch_slots) {
            bytes += slot.staging_bytes();
        }
        for (const auto & slot : a_pool) {
            bytes += slot.staging_bytes();
        }
        if (bytes != 0) {
            xdna_staging_sub(bytes);
        }
    }

    LoadedXclbin & get_or_load_xclbin(const std::string & xclbin_path) {
        if (!dev_ctx || !dev_ctx->xrt_dev) {
            throw std::runtime_error("XRT device not initialized");
        }
        auto it = xclbins.find(xclbin_path);
        if (it == xclbins.end()) {
            LoadedXclbin entry;
            entry.xclbin = xrt::xclbin(xclbin_path);
            entry.uuid   = dev_ctx->xrt_dev->register_xclbin(entry.xclbin);
            // Counts every xclbin (T1, T2, FA); after warm-up a steady forward pass adds none.
            xdna_counters().t1_xclbin_registrations.fetch_add(1, std::memory_order_relaxed);
            entry.hw_ctx = xrt::hw_context(*dev_ctx->xrt_dev, entry.uuid);
            it = xclbins.emplace(xclbin_path, std::move(entry)).first;
        } else if (!it->second.hw_ctx) {
            it->second.hw_ctx = xrt::hw_context(*dev_ctx->xrt_dev, it->second.uuid);
        }
        active_xclbin_path = xclbin_path;
        return it->second;
    }

    xrt::kernel & get_or_load_kernel(const std::string & xclbin_path, const std::string & kernel_name) {
        LoadedXclbin & entry = get_or_load_xclbin(xclbin_path);
        const std::string kname = kernel_name.empty() ? std::string("MLIR_AIE") : kernel_name;
        auto kit = entry.kernels.find(kname);
        if (kit == entry.kernels.end()) {
            xrt::kernel krnl(entry.hw_ctx, kname);
            kit = entry.kernels.emplace(kname, std::move(krnl)).first;
        }
        return kit->second;
    }

    void teardown_and_recreate_hw_context(const std::string & xclbin_path) noexcept {
        try {
            ring.reset();
            for (auto & slot : batch_slots) {
                slot.reset();
            }
            for (auto & a_slot : a_pool) {
                a_slot.reset();
            }

            if (xclbin_path.empty()) {
                for (auto & kv : xclbins) {
                    kv.second.kernels.clear();
                    kv.second.hw_ctx = xrt::hw_context();
                }
                if (dev_ctx && dev_ctx->xrt_available && dev_ctx->xrt_dev && !active_xclbin_path.empty()) {
                    auto it = xclbins.find(active_xclbin_path);
                    if (it != xclbins.end()) {
                        it->second.hw_ctx = xrt::hw_context(*dev_ctx->xrt_dev, it->second.uuid);
                    }
                }
                return;
            }

            auto it = xclbins.find(xclbin_path);
            if (it != xclbins.end()) {
                it->second.kernels.clear();
                it->second.hw_ctx = xrt::hw_context();
                if (dev_ctx && dev_ctx->xrt_available && dev_ctx->xrt_dev) {
                    it->second.hw_ctx = xrt::hw_context(*dev_ctx->xrt_dev, it->second.uuid);
                }
            }
        } catch (const std::exception & e) {
            XDNA_LOG(LogLevel::WARN, "hw_context recreation warning: %s", e.what());
        } catch (...) {
        }
    }

    XdnaDispatchStatus handle_fault_recovery(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend,
        xrt::run *           active_run,
        const std::string &  xclbin_path,
        const char *         reason) noexcept {
        XDNA_LOG(LogLevel::WARN, "R-9 NPU fault recovery triggered (%s); failing over to CPU",
                 reason ? reason : "unknown");

        // R-9: Always abort active run BEFORE tearing down & recreating hw_context.
        if (active_run && *active_run) {
            try {
                active_run->abort();
            } catch (...) {
            }
            *active_run = xrt::run();
        }

        teardown_and_recreate_hw_context(xclbin_path);
        if (dev_ctx) {
            dev_ctx->record_fault();
        }
        xdna_stats_record_hw_fault();

        const bool cpu_ok = recompute_single_node_on_cpu(dst, hax_cpu_backend);
        return cpu_ok ? XdnaDispatchStatus::RECOVERED_FROM_FAULT : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    XdnaDispatchStatus handle_batch_fault_recovery(
        struct ggml_tensor * const * nodes,
        size_t                       n_nodes,
        ggml_backend_t               hax_cpu_backend,
        std::vector<xrt::run> *      active_runs,
        xrt::runlist *               active_runlist,
        const std::string &          xclbin_path,
        const char *                 reason,
        XdnaBatchStats &             stats) noexcept {
        XDNA_LOG(LogLevel::WARN, "R-9 batch NPU fault recovery triggered (%s); failing over %zu node(s) to CPU",
                 reason ? reason : "unknown", n_nodes);

        // R-9: Always abort all active runs BEFORE resetting runlist and recreating hw_context.
        if (active_runs) {
            for (auto & r : *active_runs) {
                if (r) {
                    try {
                        r.abort();
                    } catch (...) {
                    }
                }
            }
            active_runs->clear();
        }
        if (active_runlist) {
            try {
                active_runlist->reset();
            } catch (...) {
            }
        }

        teardown_and_recreate_hw_context(xclbin_path);
        if (dev_ctx) {
            dev_ctx->record_fault();
        }
        xdna_stats_record_hw_fault();

        bool all_ok = true;
        for (size_t i = 0; i < n_nodes; ++i) {
            if (nodes[i] && recompute_single_node_on_cpu(nodes[i], hax_cpu_backend)) {
                ++stats.ops_fault_recovered;
            } else {
                all_ok = false;
            }
        }
        return all_ok ? XdnaDispatchStatus::RECOVERED_FROM_FAULT : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }
#else
    XdnaDispatchStatus handle_fault_recovery(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend,
        void *               active_run,
        const std::string &  xclbin_path,
        const char *         reason) noexcept {
        (void) active_run;
        (void) xclbin_path;
        XDNA_LOG(LogLevel::WARN, "R-9 NPU fault recovery triggered (%s); failing over to CPU",
                 reason ? reason : "unknown");
        if (dev_ctx) {
            dev_ctx->record_fault();
        }
        xdna_stats_record_hw_fault();
        const bool cpu_ok = recompute_single_node_on_cpu(dst, hax_cpu_backend);
        return cpu_ok ? XdnaDispatchStatus::RECOVERED_FROM_FAULT : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    XdnaDispatchStatus handle_batch_fault_recovery(
        struct ggml_tensor * const * nodes,
        size_t                       n_nodes,
        ggml_backend_t               hax_cpu_backend,
        void *                       active_runs,
        void *                       active_runlist,
        const std::string &          xclbin_path,
        const char *                 reason,
        XdnaBatchStats &             stats) noexcept {
        (void) active_runs;
        (void) active_runlist;
        (void) xclbin_path;
        XDNA_LOG(LogLevel::WARN, "R-9 batch NPU fault recovery triggered (%s); failing over %zu node(s) to CPU",
                 reason ? reason : "unknown", n_nodes);
        if (dev_ctx) {
            dev_ctx->record_fault();
        }
        xdna_stats_record_hw_fault();
        bool all_ok = true;
        for (size_t i = 0; i < n_nodes; ++i) {
            if (nodes[i] && recompute_single_node_on_cpu(nodes[i], hax_cpu_backend)) {
                ++stats.ops_fault_recovered;
            } else {
                all_ok = false;
            }
        }
        return all_ok ? XdnaDispatchStatus::RECOVERED_FROM_FAULT : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }
#endif

    // Internal locked helpers (caller holds dev_ctx->exec_mu and impl_->mu)
    XdnaDispatchStatus execute_mul_mat_locked(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend,
        bool                 skip_fault_inject_check = false) noexcept;

    XdnaDispatchStatus execute_mul_mat_id_locked(
        struct ggml_tensor * dst,
        ggml_backend_t       hax_cpu_backend,
        bool                 skip_fault_inject_check = false) noexcept;
};
#pragma GCC diagnostic pop

XdnaExecEngine::XdnaExecEngine(XdnaDeviceContext * dev_ctx)
    : impl_(std::make_unique<Impl>()) {
    impl_->dev_ctx = dev_ctx;
    impl_->t2cache.set_enabled(t2_stream_cache_enabled_from_env());
}

XdnaExecEngine::~XdnaExecEngine() = default;

namespace {

bool is_npu_supported_weight_dtype(ggml_type wtype) noexcept {
    if (wtype == GGML_TYPE_Q8_0 || wtype == GGML_TYPE_NVFP4) {
        return false;
    }
#if GGML_BACKEND_API_VERSION >= 3
    if (ggml_needs_scale(wtype)) {
        return false;
    }
#endif
    return xdna_dtype_supported_by_npu(wtype);
}

bool op_has_unsupported_scale_or_prec(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return true;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        for (int i = 2; i < GGML_MAX_SRC; ++i) {
            if (op->src[i] != nullptr) {
                return true;
            }
        }
#if GGML_BACKEND_API_VERSION >= 3
        if (ggml_prec_get_acc(op) == GGML_PREC_F32 ||
            ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
            return true;
        }
#else
        if (static_cast<enum ggml_prec>(ggml_get_op_params_i32(op, 0)) == GGML_PREC_F32) {
            return true;
        }
#endif
    } else if (op->op == GGML_OP_MUL_MAT_ID) {
        for (int i = 3; i < GGML_MAX_SRC; ++i) {
            if (op->src[i] != nullptr) {
                return true;
            }
        }
#if GGML_BACKEND_API_VERSION >= 3
        if (ggml_prec_get_acc(op) == GGML_PREC_F32 ||
            ggml_prec_get_src(op, 1) == GGML_PREC_F32) {
            return true;
        }
#else
        if (static_cast<enum ggml_prec>(ggml_get_op_params_i32(op, 0)) == GGML_PREC_F32) {
            return true;
        }
#endif
    } else if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        for (int i = 4; i < GGML_MAX_SRC; ++i) {
            if (op->src[i] != nullptr) {
                return true;
            }
        }
        // v2 and v3 both keep the FA precision in op_params[3] behind this getter.
        if (ggml_flash_attn_ext_get_prec(op) == GGML_PREC_F32) {
            return true;
        }
    }
    return false;
}

} // namespace

bool XdnaExecEngine::has_xclbin_for_dtype(ggml_type wtype) const noexcept {
    if (!is_npu_supported_weight_dtype(wtype)) {
        return false;
    }
    try {
        const auto & cfg = XdnaConfig::get();
        const auto names = candidate_xclbin_names(wtype);
        for (const auto & name : names) {
            if (!cfg.xclbin_dir.empty() && file_readable(cfg.xclbin_dir + "/" + name)) {
                return true;
            }
            if (!cfg.cache_dir.empty()) {
                if (file_readable(cfg.cache_dir + "/" + name) ||
                    file_readable(cfg.cache_dir + "/kernels/" + name) ||
                    file_readable(cfg.cache_dir + "/aie2p/" + name)) {
                    return true;
                }
            }
        }
    } catch (...) {
    }
    return false;
}

bool XdnaExecEngine::supports_mul_mat_shape(
    const struct ggml_tensor * op,
    bool *                     no_npu_kernel) const noexcept {
    if (no_npu_kernel) {
        *no_npu_kernel = false;
    }
    if (!op || !op->src[0] || !op->src[1]) {
        return false;
    }
    if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    if (op->op == GGML_OP_MUL_MAT_ID && !op->src[2]) {
        return false;
    }
    if (op_has_unsupported_scale_or_prec(op)) {
        return false;
    }

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    if (!is_npu_supported_weight_dtype(src0->type)) {
        return false;
    }
    if (ggml_is_transposed(src0)) {
        return false;
    }
    if (src0->nb[0] != ggml_type_size(src0->type) ||
        src0->nb[1] != ggml_row_size(src0->type, src0->ne[0])) {
        return false;
    }
    if (op->type != GGML_TYPE_F32 || op->nb[0] != sizeof(float)) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 &&
        src1->type != GGML_TYPE_F16 &&
        src1->type != GGML_TYPE_BF16) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K <= 0 || N <= 0 || src1->ne[1] <= 0) {
        return false;
    }
    if (src1->ne[0] != K || op->ne[0] != N) {
        return false;
    }

    // R-5: Q4_K / Q6_K / Q5_K require K % 256 == 0 (XDNA_K_STEP).
    // For Q6_K, odd-(K/256) uses 2-row coalesced ShimDMA when K <= XDNA_APR_K_CHUNK (4096),
    // and rejects odd-(K/256) when K > XDNA_APR_K_CHUNK (e.g. K=11008) for safe CPU fallback.
    if (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q5_K) {
        if (K % static_cast<int64_t>(XDNA_K_STEP) != 0) {
            return false;
        }
        if (src0->type == GGML_TYPE_Q6_K &&
            ((K / 256) % 2 != 0) &&
            K > static_cast<int64_t>(XDNA_APR_K_CHUNK)) {
            return false;
        }
    } else {
        if (K % static_cast<int64_t>(XDNA_TILE_K) != 0) {
            return false;
        }
    }

    // Which dispatch path could actually run this (dtype, N, K)? Everything below mirrors the
    // execute_*_locked paths. M never disqualifies a shape: it is padded to an M tile.
    auto reject_no_kernel = [no_npu_kernel]() noexcept {
        if (no_npu_kernel) {
            *no_npu_kernel = true;
        }
        return false;
    };
    const XdnaConfig & cfg = XdnaConfig::get();
    if (op->op == GGML_OP_MUL_MAT_ID) {
        // No T1 bundle path for MoE: only the opt-in T2 stream, and only without K chunking.
        if (!cfg.t1.allow_t2 || K > static_cast<int64_t>(XDNA_APR_K_CHUNK)) {
            return reject_no_kernel();
        }
        return true;
    }
    if (cfg.t1.allow_t2) {
        return true; // T2 pads N to the macro tile and chunks K
    }
    // T1 static IRON bundles only. N must be a whole number of macro tiles (cols * n_core).
    const char * dtype = t1_dtype_tag(src0->type);
    if (!dtype) {
        return reject_no_kernel();
    }
    const int64_t n_macro = static_cast<int64_t>(xdna_pad_n_for_dtype(1, src0->type)); // 8 columns
    if (N % n_macro != 0 || K % static_cast<int64_t>(XDNA_K_STEP) != 0) {
        // Outside the default profile geometry (build_model_profile.py: 8 columns, K % 256). A
        // 4-column build halves the N macro tile and xgemm_bf16.py accepts K % 64, so such a
        // shape counts only when its bundle is really installed.
        if (N % (n_macro / 2) != 0) {
            return reject_no_kernel();
        }
        try {
            if (!impl_->t1_gate_has_bundle(cfg, dtype, N, K)) {
                return reject_no_kernel();
            }
        } catch (...) {
            return reject_no_kernel();
        }
    }

    return true;
}

bool XdnaExecEngine::supports_flash_attn_shape(const struct ggml_tensor * op) const noexcept {
    if (!op || op->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    const struct ggml_tensor * q    = op->src[0];
    const struct ggml_tensor * k    = op->src[1];
    const struct ggml_tensor * v    = op->src[2];
    const struct ggml_tensor * mask = op->src[3];
    if (!q || !k || !v) {
        return false;
    }
    if (op_has_unsupported_scale_or_prec(op)) {
        // Attention sinks / extra srcs / GGML_PREC_F32 are handled on CPU
        return false;
    }

    if (op->type != GGML_TYPE_F32) {
        return false;
    }
    auto is_float_kv_q = [](ggml_type t) noexcept {
        return t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16;
    };
    if (!is_float_kv_q(q->type) || !is_float_kv_q(k->type) || !is_float_kv_q(v->type)) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask))) {
        return false;
    }

    const int64_t D = q->ne[0];
    if ((D != 64 && D != 128) || k->ne[0] != D || v->ne[0] != D) {
        return false;
    }

    const auto & cfg = XdnaConfig::get();
    const int64_t min_batch = cfg.npu_decode ? 1 : static_cast<int64_t>(std::max<int32_t>(1, cfg.min_batch));
    const int64_t M  = q->ne[1];
    const int64_t KV = k->ne[1];
    if (M <= 0 || M < min_batch || KV <= 0 || v->ne[1] != KV) {
        return false;
    }

    if (q->ne[2] <= 0 || k->ne[2] <= 0 || v->ne[2] != k->ne[2] || (q->ne[2] % k->ne[2]) != 0) {
        return false;
    }
    if (q->ne[3] <= 0 || k->ne[3] != q->ne[3] || v->ne[3] != q->ne[3]) {
        return false;
    }

    // Contiguous head dimension layout
    if (q->nb[0] != ggml_type_size(q->type) ||
        k->nb[0] != ggml_type_size(k->type) ||
        v->nb[0] != ggml_type_size(v->type) ||
        op->nb[0] != ggml_type_size(op->type)) {
        return false;
    }

    return true;
}

bool XdnaExecEngine::Impl::rank_t1_bundles(
    const struct ggml_tensor * dst,
    int64_t                    M,
    bool                       record_no_bundle) {
    if (!dst || !dst->src[0] || !dst->src[1] || M <= 0) {
        return false;
    }
    const XdnaConfig & cfg = XdnaConfig::get();
    const struct ggml_tensor * src0 = dst->src[0];
    const char * dtype = t1_dtype_tag(src0->type);
    if (!dtype) {
        if (record_no_bundle) {
            call_no_bundle = true;
        }
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    if (K <= 0 || N <= 0) {
        return false;
    }

    // Key built in a reused buffer: no allocation once its capacity has grown.
    std::string & key = t1_key_scratch;
    t1_index_key(key, cfg, dtype, N, K);
    const auto now = std::chrono::steady_clock::now();
    auto idx = t1_index.find(key);
    if (idx == t1_index.end()) {
        idx = t1_index.emplace(key, t1_scan_bundles(cfg, dtype, N, K)).first;
        if (idx->second.empty()) {
            t1_index_neg_at[key] = now;
            XDNA_LOG(LogLevel::INFO, "T1: no bundle for %s n=%lld k=%lld (profile %s); CPU fallback",
                     dtype, (long long) N, (long long) K, cfg.t1.profile.c_str());
        }
    } else if (idx->second.empty() &&
               (t1_neg_stale(t1_index_neg_at[key], now, t1_neg_ttl) || t1_gate_positive(key))) {
        // Rescan when this negative is stale, or when the gate has already found a bundle for the
        // key (the gate's negative can expire before this one, so a fresh index negative must not
        // hide a bundle the gate accepted). Positive entries are never re-scanned here (a dead
        // bundle goes via t1_bad_xclbins).
        idx->second = t1_scan_bundles(cfg, dtype, N, K);
        if (idx->second.empty()) {
            t1_index_neg_at[key] = now;
            XDNA_LOG(LogLevel::INFO, "T1: no bundle for %s n=%lld k=%lld (profile %s); CPU fallback",
                     dtype, (long long) N, (long long) K, cfg.t1.profile.c_str());
        } else {
            t1_index_neg_at.erase(key);
        }
    }
    if (idx->second.empty()) {
        if (record_no_bundle) {
            call_no_bundle = true;
        }
        return false;
    }

    // Rank pointers into the (never mutated after insertion) index entry instead of copying
    // T1Bundle values: unordered_map nodes are stable and t1_index is not touched below.
    std::vector<const T1Bundle *> & ranked = t1_ranked_scratch;
    ranked.clear();
    for (const T1Bundle & bb : idx->second) {
        ranked.push_back(&bb);
    }
    auto ranks_before = [M](const T1Bundle * a, const T1Bundle * b) {
        if (a->variant != b->variant) {
            return a->variant < b->variant;
        }
        const int64_t ca = t1_tiling_cost(M, a->m_tile);
        const int64_t cb = t1_tiling_cost(M, b->m_tile);
        return ca != cb ? ca < cb : a->m_tile > b->m_tile;
    };
    // Stable insertion sort (a handful of entries; std::stable_sort would allocate a buffer).
    for (size_t i = 1; i < ranked.size(); ++i) {
        const T1Bundle * cur = ranked[i];
        size_t           j   = i;
        for (; j > 0 && ranks_before(cur, ranked[j - 1]); --j) {
            ranked[j] = ranked[j - 1];
        }
        ranked[j] = cur;
    }
    return !ranked.empty();
}

int64_t XdnaExecEngine::Impl::top_ranked_t1_tile(
    const struct ggml_tensor * dst,
    int64_t                    M) {
    if (!rank_t1_bundles(dst, M, /*record_no_bundle=*/false)) {
        return 0;
    }
    for (const T1Bundle * bp : t1_ranked_scratch) {
        if (t1_bad_xclbins.count(bp->xclbin) == 0) {
            return bp->m_tile;
        }
    }
    return 0;
}

bool XdnaExecEngine::Impl::try_execute_t1(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend,
    XdnaDispatchStatus & status) {
    const auto t_begin = std::chrono::steady_clock::now();

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    const char * dtype = t1_dtype_tag(src0->type);
    if (!dtype) {
        call_no_bundle = true;
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (dst->op != GGML_OP_MUL_MAT || ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
        op_has_unsupported_scale_or_prec(dst) || !is_npu_supported_weight_dtype(src0->type) ||
        dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float) ||
        (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_BF16) ||
        ggml_is_transposed(src0) || src0->nb[0] != ggml_type_size(src0->type) ||
        K <= 0 || N <= 0 || M <= 0 || src1->ne[0] != K || dst->ne[0] != N || dst->ne[1] != M ||
        K % ggml_blck_size(src0->type) != 0) {
        return false;
    }

    if (!rank_t1_bundles(dst, M, /*record_no_bundle=*/true)) {
        return false;
    }
    std::vector<const T1Bundle *> & ranked = t1_ranked_scratch;

    const size_t row_bytes = static_cast<size_t>(K / ggml_blck_size(src0->type)) * ggml_type_size(src0->type);
    const size_t eb        = static_cast<size_t>(N) * row_bytes;

#if defined(GGML_XDNA_HAS_XRT)
    if (!dev_ctx->xrt_available || !dev_ctx->xrt_dev || !src1->data || !dst->data) {
        return false;
    }

    for (const T1Bundle * bp : ranked) {
        const T1Bundle & b = *bp;
        if (t1_bad_xclbins.count(b.xclbin) != 0) {
            continue;
        }
        const size_t    m_tile = static_cast<size_t>(b.m_tile);
        const size_t    ea     = m_tile * static_cast<size_t>(K) * sizeof(uint16_t);
        const size_t    ec     = m_tile * static_cast<size_t>(N) * sizeof(float);
        const T1Insts * ins    = t1_load_insts(b, ea, eb, ec);
        if (!ins) {
            continue;
        }
        // Buffer spans cover every byte the stream's DMAs touch (Q6_K windows over-read B).
        auto page = [](size_t n) { return (n + XDNA_PAGE_ALIGNMENT - 1) / XDNA_PAGE_ALIGNMENT * XDNA_PAGE_ALIGNMENT; };
        const size_t a_span     = page(std::max(ea, ins->val.arg_extent[0]));
        const size_t b_need     = std::max(eb, ins->val.arg_extent[1]);
        const size_t b_span     = page(b_need);
        const size_t c_span     = page(std::max(ec, ins->val.arg_extent[2]));
        const size_t inst_bytes = ins->words.size() * sizeof(uint32_t);

        xrt::run active_run;
        bool     in_flight = false; // true from run.start() until C is back on the host
        try {
            xrt::kernel & krnl = t1_kernel(b.xclbin);
            ring.ensure(*dev_ctx->xrt_dev, krnl, a_span, 0, c_span, inst_bytes);
            // Instruction stream: copy + flush only when a different .insts.bin was last
            // synced. Checked after ensure(), which clears the tag if it reallocated bo_inst.
            // The tag is cleared before the copy and set only after a successful sync, so a
            // throw mid-update never leaves a valid-looking tag over a half-written stream.
            if (ring.last_t1_insts_path != b.insts) {
                ring.invalidate_inst_tag();
                std::memcpy(ring.ptr_inst, ins->words.data(), inst_bytes);
                ring.bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, inst_bytes, 0);
                ring.last_t1_insts_path = b.insts;
            }

            size_t              weight_base_offset = 0;
            XdnaBufferContext * w_ctx = xdna_get_buffer_ctx(src0, &weight_base_offset);

            const int64_t ne2 = dst->ne[2];
            const int64_t ne3 = dst->ne[3];
            const int64_t r2  = std::max<int64_t>(1, ne2 / std::max<int64_t>(1, src0->ne[2]));
            const int64_t r3  = std::max<int64_t>(1, ne3 / std::max<int64_t>(1, src0->ne[3]));

            const int64_t max_tdr    = std::max<int64_t>(XDNA_MIN_TIMEOUT_MS,
                                                         static_cast<int64_t>(dev_ctx->tdr_timeout_ms) - 100);
            const int64_t timeout_ms = std::max(
                compute_dispatch_timeout_ms(dev_ctx, m_tile, static_cast<size_t>(N), static_cast<size_t>(K)),
                std::min(XDNA_T1_MIN_TIMEOUT_MS, max_tdr));

            uint64_t slices    = 0;
            uint64_t kernel_ns = 0;

            for (int64_t b1 = 0; b1 < ne3; ++b1) {
                for (int64_t b0 = 0; b0 < ne2; ++b0) {
                    const size_t batch_w_off = static_cast<size_t>(b0 / r2) * src0->nb[2] +
                                               static_cast<size_t>(b1 / r3) * src0->nb[3];

                    auto stage_b = [&]() {
                        ring.ensure(*dev_ctx->xrt_dev, krnl, a_span, b_span, c_span, inst_bytes);
                        const uint8_t * base = nullptr;
                        if (src0->data) {
                            base = static_cast<const uint8_t *>(src0->data) + batch_w_off;
                        } else if (w_ctx && w_ctx->base_ptr) {
                            base = static_cast<const uint8_t *>(w_ctx->base_ptr) + weight_base_offset + batch_w_off;
                        } else {
                            throw std::runtime_error("src0->data is null for weight staging");
                        }
                        if (src0->nb[1] == row_bytes) {
                            std::memcpy(ring.ptr_b, base, eb);
                        } else {
                            for (int64_t n = 0; n < N; ++n) {
                                std::memcpy(ring.ptr_b + static_cast<size_t>(n) * row_bytes,
                                            base + static_cast<size_t>(n) * src0->nb[1], row_bytes);
                            }
                        }
                        std::memset(ring.ptr_b + eb, 0, b_span - eb);
                        ring.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, b_span, 0);
                        return ring.bo_b;
                    };

                    // Weights: zero-copy view of the XDNA host buffer when possible, else staged.
                    xrt::bo bo_b;
                    bool    zero_copy = false;
                    const size_t w_off = weight_base_offset + batch_w_off;
                    if (!t1_no_zero_copy && w_ctx && w_ctx->bo && src0->nb[1] == row_bytes && w_off % 64 == 0) {
                        try {
                            const size_t parent = w_ctx->bo->size();
                            if (w_off <= parent && b_need <= parent - w_off) {
                                xdna_sync_buffer_if_dirty(w_ctx);
                                bo_b      = w_off == 0 ? *w_ctx->bo : xrt::bo(*w_ctx->bo, b_need, w_off);
                                zero_copy = true;
                            }
                        } catch (const std::exception & e) {
                            t1_no_zero_copy = true;
                            XDNA_LOG(LogLevel::INFO, "T1: weight sub-BO rejected (%s); staging weights", e.what());
                        }
                    }
                    if (!zero_copy) {
                        bo_b = stage_b();
                    }

                    // One xrt::run per (b0, b1): every argument (inst, A, B, C BOs and the
                    // word count) is fixed across the M-slices of this weight view, so the
                    // run is restarted with start()/wait2() exactly like xrt_harness.py does.
                    // A new B view (next batch slice) gets a fresh run. The completed run is
                    // released at the end of this (b0, b1) iteration, before the bo_b view it
                    // references goes out of scope. No run outlives this call (t1_evict_all()).
                    for (int64_t m_off = 0; m_off < M; m_off += b.m_tile) {
                        const int64_t m_real = std::min<int64_t>(b.m_tile, M - m_off);
                        // Full `ea` sync: the zero-filled padding rows must reach the device.
                        xdna_stage_activations_bf16_subrange(
                            src1, ring.ptr_a, 0, K, m_off, m_real, b.m_tile, b0, b1);
                        ring.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, ea, 0);

                        if (!active_run) {
                            auto make_run = [&]() {
                                xrt::run r(krnl);
                                r.set_arg(0, uint32_t(3));
                                r.set_arg(1, ring.bo_inst);
                                r.set_arg(2, static_cast<uint32_t>(ins->words.size()));
                                r.set_arg(3, ring.bo_a);
                                r.set_arg(4, bo_b);
                                r.set_arg(5, ring.bo_c);
                                return r;
                            };
                            try {
                                active_run = make_run();
                            } catch (const std::exception & e) {
                                if (!zero_copy) {
                                    throw;
                                }
                                t1_no_zero_copy = true;
                                zero_copy       = false;
                                XDNA_LOG(LogLevel::INFO,
                                         "T1: weight BO rejected as kernel argument (%s); staging weights", e.what());
                                bo_b       = stage_b();
                                active_run = make_run();
                            }
                        }

                        const auto k0 = std::chrono::steady_clock::now();
                        in_flight = true;
                        active_run.start();
                        const std::cv_status wait_st = active_run.wait2(std::chrono::milliseconds(timeout_ms));
                        const auto k1 = std::chrono::steady_clock::now();
                        if (wait_st == std::cv_status::timeout || active_run.state() != ERT_CMD_STATE_COMPLETED) {
                            status = handle_fault_recovery(
                                dst, hax_cpu_backend, &active_run, b.xclbin,
                                wait_st == std::cv_status::timeout ? "T1 run.wait2 timeout" : "T1 run not completed");
                            t1_evict_all();
                            return true;
                        }
                        // Only the m_real rows that are unstaged need to come back (the padded
                        // tail of a partial last slice is discarded).
                        ring.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE,
                                       static_cast<size_t>(m_real) * static_cast<size_t>(N) * sizeof(float), 0);
                        in_flight = false;

                        xdna_unstage_output_f32_subrange(ring.ptr_c, dst, N, N, m_off, m_real, b0, b1, false);
                        kernel_ns += static_cast<uint64_t>(
                            std::chrono::duration_cast<std::chrono::nanoseconds>(k1 - k0).count());
                        ++slices;
                    }
                    active_run = xrt::run(); // completed: release before bo_b is destroyed
                }
            }

            XdnaT1OpRecord rec;
            rec.dtype     = dtype;
            rec.n         = N;
            rec.k         = K;
            rec.slices    = slices;
            rec.flops     = 2ull * static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * static_cast<uint64_t>(K) *
                            static_cast<uint64_t>(ne2) * static_cast<uint64_t>(ne3);
            rec.kernel_ns = kernel_ns;
            rec.wall_ns   = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - t_begin).count());
            xdna_stats_record_t1(rec);
            status = XdnaDispatchStatus::OK_NPU;
            return true;
        } catch (const std::exception & e) {
            if (in_flight) {
                status = handle_fault_recovery(dst, hax_cpu_backend, &active_run, b.xclbin, e.what());
                t1_evict_all();
                return true;
            }
            // Setup failure (register, hw_context, BO): not a hardware fault. Release any
            // (completed) run of this bundle before the next bundle opens its context.
            active_run = xrt::run();
            XDNA_LOG(LogLevel::WARN, "T1: cannot set up %s (%s); bundle disabled", b.xclbin.c_str(), e.what());
            t1_bad_xclbins.insert(b.xclbin);
        } catch (...) {
            if (in_flight) {
                status = handle_fault_recovery(dst, hax_cpu_backend, &active_run, b.xclbin, "unknown T1 exception");
                t1_evict_all();
                return true;
            }
            active_run = xrt::run();
            t1_bad_xclbins.insert(b.xclbin);
        }
    }
    return false;
#else
    // Without XRT the bundles are still resolved and validated, then run on the CPU.
    for (const T1Bundle * bp : ranked) {
        const T1Bundle & b      = *bp;
        const size_t     m_tile = static_cast<size_t>(b.m_tile);
        if (t1_load_insts(b, m_tile * static_cast<size_t>(K) * sizeof(uint16_t), eb,
                          m_tile * static_cast<size_t>(N) * sizeof(float))) {
            break;
        }
    }
    (void) hax_cpu_backend;
    (void) status;
    (void) t_begin;
    return false;
#endif
}

XdnaDispatchStatus XdnaExecEngine::Impl::execute_mul_mat_locked(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend,
    bool                 skip_fault_inject_check) noexcept {
    if (!dst || !dst->src[0] || !dst->src[1]) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    if (!dev_ctx || dev_ctx->unhealthy.load(std::memory_order_acquire)) {
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    try {
        // 1. R-9 Fault-Injection Hook (exercises exact TDR/fault recovery & CPU failover path)
        if (!skip_fault_inject_check && is_fault_injected()) {
            return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, "GGML_XDNA_INJECT_FAULT");
        }

        if (op_has_unsupported_scale_or_prec(dst) || !is_npu_supported_weight_dtype(dst->src[0]->type)) {
            return cpu_fallback(dst, hax_cpu_backend);
        }

        // 2. T1 precompiled IRON bundle (ACCEL mode, profile != off)
        const XdnaConfig & cfg = XdnaConfig::get();
        if (t1_active(cfg)) {
            XdnaDispatchStatus t1_status = XdnaDispatchStatus::FAILED_UNRECOVERABLE;
            try {
                if (try_execute_t1(dst, hax_cpu_backend, t1_status)) {
                    return t1_status;
                }
            } catch (const std::exception & e) {
                // Raised outside any XRT run (bundle scan / load): never an R-9 fault.
                XDNA_LOG(LogLevel::WARN, "T1: bundle lookup failed (%s); CPU fallback", e.what());
                return cpu_fallback(dst, hax_cpu_backend);
            }
        }
        // The legacy host-generated T2 stream is opt-in: it does not match static IRON xclbins.
        if (!cfg.t1.allow_t2) {
            return cpu_fallback(dst, hax_cpu_backend);
        }

        const struct ggml_tensor * src0 = dst->src[0];
        const struct ggml_tensor * src1 = dst->src[1];

        const int64_t K      = src0->ne[0];
        const int64_t N_real = src0->ne[1];
        const int64_t M_real = src1->ne[1];
        const size_t  N_padded = xdna_pad_n_for_dtype(static_cast<size_t>(N_real), src0->type);

        const std::vector<MSlice> m_slices = build_m_slices(M_real);
        const std::vector<KChunk> k_chunks = build_k_chunks(K);
        if (m_slices.empty() || k_chunks.empty()) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

        // 3. Build/load instruction sequences + static BD validation for ALL (k_chunk, m_slice)
        //    pairs before any hardware submission.
        const size_t n_k = k_chunks.size();
        const size_t n_m = m_slices.size();
        // Memoized, statically BD-validated sequences (V3-D5): steady state does no disk load.
        std::vector<std::shared_ptr<const XdnaT2Seq>> seq_ptrs(n_k * n_m);

        for (size_t ki = 0; ki < n_k; ++ki) {
            for (size_t mi = 0; mi < n_m; ++mi) {
                XdnaKernelShapeKey key;
                key.wtype        = src0->type;
                key.M_padded     = static_cast<uint32_t>(m_slices[mi].m_padded);
                key.N_padded     = static_cast<uint32_t>(N_padded);
                key.K            = static_cast<uint32_t>(k_chunks[ki].k_len);
                key.coalesce_2r  = compute_q6k_coalesce_2r(src0->type, k_chunks[ki].k_len);
                key.accumulate_c = k_chunks[ki].accumulate_c;

                std::string err;
                bool        rejected = false;
                seq_ptrs[ki * n_m + mi] = t2_sequence(key, &err, &rejected);
                if (!seq_ptrs[ki * n_m + mi]) {
                    if (rejected) {
                        XDNA_LOG(LogLevel::ERROR, "Static BD validation rejected stream: %s; falling back to CPU",
                                 err.c_str());
                    } else {
                        XDNA_LOG(LogLevel::DEBUG, "Sequence build fallback to CPU (%s)", err.c_str());
                    }
                    return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                        ? XdnaDispatchStatus::OK_CPU_FALLBACK
                        : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
                }
                const XdnaInstSequence & seq = seq_ptrs[ki * n_m + mi]->seq;

                if (!xclbin_file_ok(seq.xclbin_path) || !dev_ctx->xrt_available) {
                    return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                        ? XdnaDispatchStatus::OK_CPU_FALLBACK
                        : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
                }
            }
        }

#if defined(GGML_XDNA_HAS_XRT)
        // 4. Hardware NPU dispatch via XRT
        xrt::run active_run;
        std::string current_xclbin = seq_ptrs[0]->seq.xclbin_path;
        try {
            size_t weight_base_offset = 0;
            XdnaBufferContext * w_ctx = xdna_get_buffer_ctx(src0, &weight_base_offset);
            const bool is_k_chunked = (K > static_cast<int64_t>(XDNA_APR_K_CHUNK));
            const bool can_zero_copy_b = (!is_k_chunked && w_ctx && w_ctx->bo);

            if (can_zero_copy_b) {
                xdna_sync_buffer_if_dirty(w_ctx);
            }

            const int64_t ne2 = dst->ne[2];
            const int64_t ne3 = dst->ne[3];
            const int64_t r2  = std::max<int64_t>(1, ne2 / std::max<int64_t>(1, src0->ne[2]));
            const int64_t r3  = std::max<int64_t>(1, ne3 / std::max<int64_t>(1, src0->ne[3]));

            size_t max_m_padded = 0;
            for (const auto & ms : m_slices) {
                max_m_padded = std::max(max_m_padded, ms.m_padded);
            }

            for (int64_t b1 = 0; b1 < ne3; ++b1) {
                for (int64_t b0 = 0; b0 < ne2; ++b0) {
                    const size_t batch_w_off =
                        static_cast<size_t>(b0 / r2) * src0->nb[2] +
                        static_cast<size_t>(b1 / r3) * src0->nb[3];

                    for (size_t ki = 0; ki < n_k; ++ki) {
                        const KChunk & kc = k_chunks[ki];
                        const XdnaInstSequence & seq0 = seq_ptrs[ki * n_m]->seq;
                        current_xclbin = seq0.xclbin_path;

                        xrt::kernel & krnl = get_or_load_kernel(seq0.xclbin_path, seq0.kernel_name);

                        size_t max_inst_bytes = 0;
                        size_t max_b_bytes    = 0;
                        for (size_t mi = 0; mi < n_m; ++mi) {
                            const XdnaInstSequence & s = seq_ptrs[ki * n_m + mi]->seq;
                            max_inst_bytes = std::max(max_inst_bytes, s.words.size() * sizeof(uint32_t));
                            max_b_bytes    = std::max(max_b_bytes, s.expected_b_bytes);
                        }

                        const int64_t blck = ggml_blck_size(src0->type);
                        const size_t  type_sz = ggml_type_size(src0->type);
                        const size_t  row_chunk_bytes =
                            (static_cast<size_t>(kc.k_len) / static_cast<size_t>(blck)) * type_sz;
                        const size_t  active_b_bytes = static_cast<size_t>(N_real) * row_chunk_bytes;
                        const size_t  stage_b_bytes  = std::max(active_b_bytes, max_b_bytes);

                        const size_t max_a_bytes = max_m_padded * static_cast<size_t>(kc.k_len) * sizeof(uint16_t);
                        const size_t max_c_bytes = max_m_padded * N_padded * sizeof(float);

                        ring.ensure(
                            *dev_ctx->xrt_dev,
                            krnl,
                            max_a_bytes,
                            can_zero_copy_b ? 0 : stage_b_bytes,
                            max_c_bytes,
                            max_inst_bytes);

                        xrt::bo * bo_b_ptr = nullptr;
                        uint64_t  addr_b   = 0;

                        if (can_zero_copy_b) {
                            bo_b_ptr = w_ctx->bo.get();
                            const uint64_t base_addr = (w_ctx->bo_dev_addr != 0)
                                ? w_ctx->bo_dev_addr
                                : w_ctx->bo->address();
                            addr_b = base_addr + weight_base_offset + batch_w_off;
                        } else {
                            stage_weight_b_subrange(
                                src0,
                                w_ctx,
                                weight_base_offset,
                                batch_w_off,
                                N_real,
                                K,
                                kc.k_offset,
                                kc.k_len,
                                seq0.expected_b_bytes,
                                ring.ptr_b);
                            const size_t sync_b = std::max(active_b_bytes, seq0.expected_b_bytes);
                            ring.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_b, 0);
                            bo_b_ptr = &ring.bo_b;
                            addr_b   = ring.bo_b.address();
                        }

                        for (size_t mi = 0; mi < n_m; ++mi) {
                            const MSlice & ms = m_slices[mi];
                            const XdnaT2Seq &        seq_e = *seq_ptrs[ki * n_m + mi];
                            const XdnaInstSequence & seq   = seq_e.seq;

                            const size_t a_bytes    = ms.m_padded * static_cast<size_t>(kc.k_len) * sizeof(uint16_t);
                            const size_t c_bytes    = ms.m_padded * N_padded * sizeof(float);

                            xdna_stage_activations_bf16_subrange(
                                src1,
                                ring.ptr_a,
                                kc.k_offset,
                                kc.k_len,
                                ms.m_offset,
                                ms.m_real,
                                static_cast<int64_t>(ms.m_padded),
                                b0,
                                b1);
                            ring.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);

                            // Patch + validate (cached per sequence and A/B/C address); bo_inst is
                            // rewritten only when it does not already hold this exact stream.
                            const std::shared_ptr<const XdnaT2Patched> patched = t2_install_stream(
                                ring, seq_e, ring.bo_a.address(), addr_b, ring.bo_c.address(),
                                "Patched BD validation failed: ");

                            active_run = xrt::run(krnl);
                            const uint32_t opcode       = 3;
                            const uint32_t n_inst_words = static_cast<uint32_t>(patched->words.size());
                            active_run.set_arg(0, opcode);
                            active_run.set_arg(1, ring.bo_inst);
                            active_run.set_arg(2, n_inst_words);
                            active_run.set_arg(3, ring.bo_a);
                            active_run.set_arg(4, *bo_b_ptr);
                            active_run.set_arg(5, ring.bo_c);
                            active_run.start();

                            const int64_t timeout_ms = compute_dispatch_timeout_ms(
                                dev_ctx, ms.m_padded, N_padded, static_cast<size_t>(kc.k_len));
                            const std::cv_status wait_st = active_run.wait2(std::chrono::milliseconds(timeout_ms));
                            if (wait_st == std::cv_status::timeout) {
                                return handle_fault_recovery(
                                    dst, hax_cpu_backend, &active_run, seq.xclbin_path, "XRT run.wait2 timeout");
                            }

                            ring.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_bytes, 0);
                            xdna_unstage_output_f32_subrange(
                                ring.ptr_c,
                                dst,
                                N_real,
                                static_cast<int64_t>(N_padded),
                                ms.m_offset,
                                ms.m_real,
                                b0,
                                b1,
                                kc.accumulate_c);
                            active_run = xrt::run();
                        }
                    }
                }
            }

            return XdnaDispatchStatus::OK_NPU;
        } catch (const std::exception & e) {
            return handle_fault_recovery(dst, hax_cpu_backend, &active_run, current_xclbin, e.what());
        } catch (...) {
            return handle_fault_recovery(dst, hax_cpu_backend, &active_run, current_xclbin, "unknown XRT exception");
        }
#else
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
#endif
    } catch (const std::exception & e) {
        return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, e.what());
    } catch (...) {
        return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, "unknown exception");
    }
}

XdnaDispatchStatus XdnaExecEngine::execute_mul_mat(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend) noexcept {
    if (!dst || !dst->src[0] || !dst->src[1]) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    XdnaDeviceContext * dev_ctx = impl_->dev_ctx;
    std::unique_lock<std::mutex> dev_lk;
    if (dev_ctx) {
        dev_lk = std::unique_lock<std::mutex>(dev_ctx->exec_mu);
    }
    std::lock_guard<std::mutex> inst_lk(impl_->mu);

    impl_->call_no_bundle = false;
    const XdnaDispatchStatus st = impl_->execute_mul_mat_locked(dst, hax_cpu_backend);
    if (st == XdnaDispatchStatus::OK_CPU_FALLBACK) {
        xdna_stats_record_fallback(impl_->call_no_bundle);
    }
    return st;
}

XdnaDispatchStatus XdnaExecEngine::execute_mul_mat_batch(
    struct ggml_tensor * const * nodes,
    size_t                       n_nodes,
    ggml_backend_t               hax_cpu_backend,
    XdnaBatchStats *             stats_out,
    xdna::v2::CoEngine *         v2_co,
    const xdna::v2::SplitTable * v2_table) noexcept {
    XdnaBatchStats local_stats;
    if (stats_out) {
        *stats_out = local_stats;
    }

    if (n_nodes == 0) {
        return XdnaDispatchStatus::OK_NPU;
    }
    if (!nodes) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    local_stats.ops_total = static_cast<uint32_t>(n_nodes);

    XdnaDeviceContext * dev_ctx = impl_->dev_ctx;
    std::unique_lock<std::mutex> dev_lk;
    if (dev_ctx) {
        dev_lk = std::unique_lock<std::mutex>(dev_ctx->exec_mu);
    }
    std::lock_guard<std::mutex> inst_lk(impl_->mu);

    bool fallbacks_recorded = false; // the T1 loop records them per node, with the reason
    auto finish = [&](XdnaDispatchStatus st) noexcept {
        if (!fallbacks_recorded) {
            xdna_stats_record_fallback(false, local_stats.ops_cpu_fallback);
        }
        if (stats_out) {
            *stats_out = local_stats;
        }
        return st;
    };

    if (!dev_ctx || dev_ctx->unhealthy.load(std::memory_order_acquire)) {
        bool all_ok = true;
        for (size_t i = 0; i < n_nodes; ++i) {
            if (nodes[i] && recompute_single_node_on_cpu(nodes[i], hax_cpu_backend)) {
                ++local_stats.ops_cpu_fallback;
            } else {
                all_ok = false;
            }
        }
        return finish(all_ok ? XdnaDispatchStatus::OK_CPU_FALLBACK : XdnaDispatchStatus::FAILED_UNRECOVERABLE);
    }

    try {
        // R-9 Fault-Injection Hook for batch path
        if (is_fault_injected()) {
            const XdnaDispatchStatus st = impl_->handle_batch_fault_recovery(
                nodes, n_nodes, hax_cpu_backend, nullptr, nullptr, impl_->active_xclbin_path,
                "GGML_XDNA_INJECT_FAULT", local_stats);
            return finish(st);
        }

        bool saw_fault_recovery = false;
        bool saw_unrecoverable  = false;

        // v2 in-wave co-execution (only when v2_co != nullptr; mode OFF never enters here).
        if (v2_co != nullptr) {
            fallbacks_recorded = true;
            static const xdna::v2::SplitTable kEmptyTable;
            const xdna::v2::SplitTable & table = v2_table ? *v2_table : kEmptyTable;
            const XdnaConfig & cfg = XdnaConfig::get();
            const int64_t threshold = cfg.npu_decode ? 1 : static_cast<int64_t>(cfg.min_batch);
            const bool check_t1_tile = t1_active(cfg);

            auto with_cotask_tensor = [&](const xdna::v2::CoTask & task, auto && fn) -> bool {
                struct ggml_tensor * node = task.node;
                if (!node || !node->src[0] || !node->src[1]) {
                    return false;
                }
                if (task.m_begin == 0 && task.m_end == node->ne[1]) {
                    return fn(node);
                }
                const int64_t m = task.m_end - task.m_begin;
                if (m <= 0 || task.m_begin < 0 || task.m_end > node->ne[1]) {
                    return false;
                }
                const size_t ctx_sz = ggml_tensor_overhead() * 4 + 128;
                std::vector<uint8_t> storage(ctx_sz);
                struct ggml_init_params ip{ctx_sz, storage.data(), /*no_alloc=*/true};
                struct ggml_context * ctx = ggml_init(ip);
                if (!ctx) {
                    return false;
                }
                struct ggml_tensor * x = ggml_view_2d(
                    ctx, node->src[1], node->src[1]->ne[0], m,
                    node->src[1]->nb[1], static_cast<size_t>(task.m_begin) * node->src[1]->nb[1]);
                x->buffer = node->src[1]->buffer;
                struct ggml_tensor * y = ggml_view_2d(
                    ctx, node, node->ne[0], m,
                    node->nb[1], static_cast<size_t>(task.m_begin) * node->nb[1]);
                struct ggml_tensor * mm = ggml_mul_mat(ctx, node->src[0], x);
                mm->data   = y->data;
                mm->buffer = node->buffer;
                mm->flags  = node->flags;
                const bool ok = fn(mm);
                ggml_free(ctx);
                return ok;
            };

            auto npu_fn = [&](const xdna::v2::CoTask & task) -> bool {
                return with_cotask_tensor(task, [&](struct ggml_tensor * op) -> bool {
                    impl_->call_no_bundle = false;
                    const XdnaDispatchStatus nst = (op->op == GGML_OP_MUL_MAT_ID)
                        ? impl_->execute_mul_mat_id_locked(op, hax_cpu_backend, /*skip_fault_inject_check=*/true)
                        : impl_->execute_mul_mat_locked(op, hax_cpu_backend, /*skip_fault_inject_check=*/true);
                    if (nst == XdnaDispatchStatus::OK_NPU) {
                        ++local_stats.ops_npu;
                        return true;
                    }
                    if (nst == XdnaDispatchStatus::OK_CPU_FALLBACK) {
                        ++local_stats.ops_cpu_fallback;
                        xdna_stats_record_fallback(impl_->call_no_bundle);
                        return true;
                    }
                    if (nst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                        ++local_stats.ops_fault_recovered;
                        saw_fault_recovery = true;
                        return true;
                    }
                    saw_unrecoverable = true;
                    return false;
                });
            };

            auto cpu_fn = [&](const xdna::v2::CoTask & task) -> bool {
                return with_cotask_tensor(task, [&](struct ggml_tensor * op) -> bool {
                    if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                        ++local_stats.ops_cpu_fallback;
                        xdna_stats_record_fallback(false);
                        return true;
                    }
                    saw_unrecoverable = true;
                    return false;
                });
            };

            size_t wave_start = 0;
            while (wave_start < n_nodes) {
                std::vector<const struct ggml_tensor *> wave_dsts;
                size_t wave_end = wave_start;
                while (wave_end < n_nodes) {
                    struct ggml_tensor * cand = nodes[wave_end];
                    bool depends_on_wave = false;
                    if (cand) {
                        for (const struct ggml_tensor * prev_dst : wave_dsts) {
                            if (tensors_may_alias(cand->src[0], prev_dst) ||
                                tensors_may_alias(cand->src[1], prev_dst) ||
                                tensors_may_alias(cand->src[2], prev_dst)) {
                                depends_on_wave = true;
                                break;
                            }
                        }
                    }
                    if (depends_on_wave && wave_end > wave_start) {
                        break;
                    }
                    if (cand) {
                        wave_dsts.push_back(cand);
                    }
                    ++wave_end;
                }

                const size_t wave_n = wave_end - wave_start;
                xdna::v2::PlanParams params;
                if (check_t1_tile) {
                    int64_t wave_tile = 0;
                    for (size_t i = wave_start; i < wave_end; ++i) {
                        struct ggml_tensor * op = nodes[i];
                        if (!op || op->op != GGML_OP_MUL_MAT) {
                            continue;
                        }
                        const int64_t tile = impl_->top_ranked_t1_tile(op, op->ne[1]);
                        if (tile > 0) {
                            if (wave_tile == 0) {
                                wave_tile = tile;
                                params.m_align = tile;
                            } else if (wave_tile != tile) {
                                params.allow_m_split = false;
                                break;
                            }
                        }
                    }
                }

                xdna::v2::WavePlan plan = xdna::v2::plan_wave(
                    nodes + wave_start, wave_n, table, v2_co, params);

                auto npu_m_slices_valid = [&](const xdna::v2::WavePlan & p) -> bool {
                    for (const xdna::v2::CoTask & t : p.npu) {
                        if (!t.node) {
                            continue;
                        }
                        const int64_t full_m = t.node->ne[1];
                        if (t.m_begin == 0 && t.m_end == full_m) {
                            continue;
                        }
                        const int64_t m_npu = t.m_end - t.m_begin;
                        if (m_npu < threshold) {
                            return false;
                        }
                        if (check_t1_tile) {
                            const int64_t full_tile = impl_->top_ranked_t1_tile(t.node, full_m);
                            if (full_tile > 0 && impl_->top_ranked_t1_tile(t.node, m_npu) != full_tile) {
                                return false;
                            }
                        }
                    }
                    return true;
                };

                if (!npu_m_slices_valid(plan)) {
                    params.allow_m_split = false;
                    plan = xdna::v2::plan_wave(nodes + wave_start, wave_n, table, v2_co, params);
                    if (!npu_m_slices_valid(plan)) {
                        plan.co.clear();
                        plan.npu.clear();
                        for (size_t i = wave_start; i < wave_end; ++i) {
                            if (nodes[i]) {
                                plan.npu.push_back(xdna::v2::CoTask{nodes[i], 0, nodes[i]->ne[1]});
                            }
                        }
                    }
                }

                xdna::v2::WaveStats wstats{};
                const xdna::v2::WaveResult wres = xdna::v2::run_wave(plan, v2_co, npu_fn, cpu_fn, &wstats);
                xdna_stats_record_v2_wave(plan, wstats, wres);
                if (wres == xdna::v2::WaveResult::FAILED_UNRECOVERABLE) {
                    saw_unrecoverable = true;
                }

                wave_start = wave_end;
            }

            if (saw_unrecoverable) {
                return finish(XdnaDispatchStatus::FAILED_UNRECOVERABLE);
            }
            if (saw_fault_recovery) {
                return finish(XdnaDispatchStatus::RECOVERED_FROM_FAULT);
            }
            return finish(local_stats.ops_npu == 0 && local_stats.ops_cpu_fallback > 0
                              ? XdnaDispatchStatus::OK_CPU_FALLBACK
                              : XdnaDispatchStatus::OK_NPU);
        }

        // T1 mode: one node at a time, in graph order (each runs on its own static bundle).
        if (t1_active(XdnaConfig::get())) {
            fallbacks_recorded = true;
            for (size_t i = 0; i < n_nodes; ++i) {
                struct ggml_tensor * op = nodes[i];
                if (!op || !op->src[0] || !op->src[1]) {
                    saw_unrecoverable = true;
                    continue;
                }
                impl_->call_no_bundle = false;
                const XdnaDispatchStatus nst = (op->op == GGML_OP_MUL_MAT_ID)
                    ? impl_->execute_mul_mat_id_locked(op, hax_cpu_backend, /*skip_fault_inject_check=*/true)
                    : impl_->execute_mul_mat_locked(op, hax_cpu_backend, /*skip_fault_inject_check=*/true);
                if (nst == XdnaDispatchStatus::OK_NPU) {
                    ++local_stats.ops_npu;
                } else if (nst == XdnaDispatchStatus::OK_CPU_FALLBACK) {
                    ++local_stats.ops_cpu_fallback;
                    xdna_stats_record_fallback(impl_->call_no_bundle);
                } else if (nst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                    ++local_stats.ops_fault_recovered;
                    saw_fault_recovery = true;
                } else {
                    saw_unrecoverable = true;
                }
            }
            if (saw_unrecoverable) {
                return finish(XdnaDispatchStatus::FAILED_UNRECOVERABLE);
            }
            if (saw_fault_recovery) {
                return finish(XdnaDispatchStatus::RECOVERED_FROM_FAULT);
            }
            return finish(local_stats.ops_npu == 0 && local_stats.ops_cpu_fallback > 0
                              ? XdnaDispatchStatus::OK_CPU_FALLBACK
                              : XdnaDispatchStatus::OK_NPU);
        }

        // Partition into maximal contiguous independent waves to preserve RAW data dependencies
        size_t wave_start = 0;
        while (wave_start < n_nodes) {
            std::vector<const struct ggml_tensor *> wave_dsts;
            size_t wave_end = wave_start;
            while (wave_end < n_nodes) {
                struct ggml_tensor * cand = nodes[wave_end];
                bool depends_on_wave = false;
                if (cand) {
                    for (const struct ggml_tensor * prev_dst : wave_dsts) {
                        if (tensors_may_alias(cand->src[0], prev_dst) ||
                            tensors_may_alias(cand->src[1], prev_dst) ||
                            tensors_may_alias(cand->src[2], prev_dst)) {
                            depends_on_wave = true;
                            break;
                        }
                    }
                }
                if (depends_on_wave && wave_end > wave_start) {
                    break;
                }
                if (cand) {
                    wave_dsts.push_back(cand);
                }
                ++wave_end;
            }

            // Group independent wave nodes by weight dtype (first-seen order) to minimize Q4_K <-> Q6_K ctx switches
            struct DtypeGroup {
                ggml_type                    wtype = GGML_TYPE_COUNT;
                std::vector<ggml_tensor *>   ops;
            };
            std::vector<DtypeGroup> dtype_groups;
            std::vector<ggml_tensor *> moe_ops;

            for (size_t i = wave_start; i < wave_end; ++i) {
                struct ggml_tensor * op = nodes[i];
                if (!op || !op->src[0] || !op->src[1]) {
                    saw_unrecoverable = true;
                    continue;
                }
                if (!supports_mul_mat_shape(op)) {
                    if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                        ++local_stats.ops_cpu_fallback;
                    } else {
                        saw_unrecoverable = true;
                    }
                    continue;
                }
                if (op->op == GGML_OP_MUL_MAT_ID) {
                    moe_ops.push_back(op);
                    continue;
                }
                const ggml_type wt = op->src[0]->type;
                auto it = std::find_if(dtype_groups.begin(), dtype_groups.end(),
                                       [wt](const DtypeGroup & g) { return g.wtype == wt; });
                if (it == dtype_groups.end()) {
                    dtype_groups.push_back(DtypeGroup{ wt, { op } });
                } else {
                    it->ops.push_back(op);
                }
            }

#if defined(GGML_XDNA_HAS_XRT)
            // Wave-scoped shared-src1 BF16 staging cache (persists across dtype groups in the wave,
            // e.g. wq/wk [Q4_K] -> wv [Q6_K], and reuses impl_->a_pool BOs without ioctl churn).
            std::vector<std::pair<Src1StageKey, size_t>> a_cache;
            size_t a_pool_next = 0;

            auto acquire_staged_a = [&](
                const struct ggml_tensor * src1,
                int64_t                    k_off,
                int64_t                    k_len,
                int64_t                    m_off,
                int64_t                    m_real,
                size_t                     m_padded,
                int64_t                    b0,
                int64_t                    b1,
                int                        grp_a) -> XdnaAStageSlot & {
                Src1StageKey skey;
                skey.data     = src1->data;
                skey.type     = src1->type;
                skey.k_offset = k_off;
                skey.k_len    = k_len;
                skey.m_offset = m_off;
                skey.m_real   = m_real;
                skey.m_padded = m_padded;
                skey.b0       = b0;
                skey.b1       = b1;
                skey.nb0      = src1->nb[0];
                skey.nb1      = src1->nb[1];
                skey.nb2      = src1->nb[2];
                skey.nb3      = src1->nb[3];
                skey.grp_a    = grp_a;

                for (const auto & entry : a_cache) {
                    if (entry.first == skey) {
                        ++local_stats.src1_dedup_hits;
                        return impl_->a_pool[entry.second];
                    }
                }

                if (a_pool_next >= impl_->a_pool.size()) {
                    impl_->a_pool.emplace_back();
                }
                const size_t slot_idx = a_pool_next++;
                XdnaAStageSlot & a_slot = impl_->a_pool[slot_idx];
                const size_t a_bytes = m_padded * static_cast<size_t>(k_len) * sizeof(uint16_t);
                a_slot.ensure(*dev_ctx->xrt_dev, grp_a, a_bytes);

                xdna_stage_activations_bf16_subrange(
                    src1,
                    a_slot.ptr,
                    k_off,
                    k_len,
                    m_off,
                    m_real,
                    static_cast<int64_t>(m_padded),
                    b0,
                    b1);
                a_slot.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);
                a_cache.emplace_back(skey, slot_idx);
                return a_slot;
            };
#endif

            for (const auto & group : dtype_groups) {
                if (dev_ctx->unhealthy.load(std::memory_order_acquire)) {
                    for (struct ggml_tensor * op : group.ops) {
                        if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                            ++local_stats.ops_cpu_fallback;
                        } else {
                            saw_unrecoverable = true;
                        }
                    }
                    continue;
                }

                struct PreparedDispatch {
                    struct ggml_tensor * dst          = nullptr;
                    int64_t              K_total      = 0;
                    int64_t              N_real       = 0;
                    size_t               N_padded     = 0;
                    int64_t              k_offset     = 0;
                    int64_t              k_len        = 0;
                    bool                 accumulate_c = false;
                    int64_t              m_offset     = 0;
                    int64_t              m_real       = 0;
                    size_t               m_padded     = 0;
                    int64_t              b0           = 0;
                    int64_t              b1           = 0;
                    size_t               batch_w_off  = 0;
                    std::shared_ptr<const XdnaT2Seq> seq; // memoized: shared, never copied per dispatch
                };

                struct XclbinBucket {
                    std::string                   xclbin_path;
                    std::vector<PreparedDispatch> dispatches;
                    std::vector<ggml_tensor *>    unique_nodes;
                };
                std::vector<XclbinBucket> buckets;

                for (struct ggml_tensor * op : group.ops) {
                    const struct ggml_tensor * src0 = op->src[0];
                    const struct ggml_tensor * src1 = op->src[1];
                    const int64_t K      = src0->ne[0];
                    const int64_t N_real = src0->ne[1];
                    const int64_t M_real = src1->ne[1];
                    const size_t  N_padded = xdna_pad_n_for_dtype(static_cast<size_t>(N_real), src0->type);

                    const std::vector<MSlice> m_slices = build_m_slices(M_real);
                    const std::vector<KChunk> k_chunks = build_k_chunks(K);
                    if (!XdnaConfig::get().t1.allow_t2 || m_slices.empty() || k_chunks.empty()) {
                        if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                            ++local_stats.ops_cpu_fallback;
                        } else {
                            saw_unrecoverable = true;
                        }
                        continue;
                    }

                    const size_t n_k = k_chunks.size();
                    const size_t n_m = m_slices.size();
                    std::vector<std::shared_ptr<const XdnaT2Seq>> seqs(n_k * n_m);
                    bool node_ready = true;

                    for (size_t ki = 0; ki < n_k && node_ready; ++ki) {
                        for (size_t mi = 0; mi < n_m; ++mi) {
                            XdnaKernelShapeKey key;
                            key.wtype        = src0->type;
                            key.M_padded     = static_cast<uint32_t>(m_slices[mi].m_padded);
                            key.N_padded     = static_cast<uint32_t>(N_padded);
                            key.K            = static_cast<uint32_t>(k_chunks[ki].k_len);
                            key.coalesce_2r  = compute_q6k_coalesce_2r(src0->type, k_chunks[ki].k_len);
                            key.accumulate_c = k_chunks[ki].accumulate_c;

                            std::string err;
                            seqs[ki * n_m + mi] = impl_->t2_sequence(key, &err, nullptr);
                            if (!seqs[ki * n_m + mi]) {
                                node_ready = false;
                                break;
                            }
                            if (!impl_->xclbin_file_ok(seqs[ki * n_m + mi]->seq.xclbin_path) ||
                                !dev_ctx->xrt_available) {
                                node_ready = false;
                                break;
                            }
                        }
                    }

                    if (!node_ready) {
                        if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                            ++local_stats.ops_cpu_fallback;
                        } else {
                            saw_unrecoverable = true;
                        }
                        continue;
                    }

                    const int64_t ne2 = op->ne[2];
                    const int64_t ne3 = op->ne[3];
                    const int64_t r2  = std::max<int64_t>(1, ne2 / std::max<int64_t>(1, src0->ne[2]));
                    const int64_t r3  = std::max<int64_t>(1, ne3 / std::max<int64_t>(1, src0->ne[3]));

                    const std::string & xb_path = seqs[0]->seq.xclbin_path;
                    auto bit = std::find_if(buckets.begin(), buckets.end(),
                                            [&](const XclbinBucket & b) { return b.xclbin_path == xb_path; });
                    if (bit == buckets.end()) {
                        buckets.push_back(XclbinBucket{ xb_path, {}, {} });
                        bit = std::prev(buckets.end());
                    }
                    bit->unique_nodes.push_back(op);

                    for (int64_t b1 = 0; b1 < ne3; ++b1) {
                        for (int64_t b0 = 0; b0 < ne2; ++b0) {
                            const size_t batch_w_off =
                                static_cast<size_t>(b0 / r2) * src0->nb[2] +
                                static_cast<size_t>(b1 / r3) * src0->nb[3];
                            for (size_t ki = 0; ki < n_k; ++ki) {
                                for (size_t mi = 0; mi < n_m; ++mi) {
                                    PreparedDispatch pd;
                                    pd.dst          = op;
                                    pd.K_total      = K;
                                    pd.N_real       = N_real;
                                    pd.N_padded     = N_padded;
                                    pd.k_offset     = k_chunks[ki].k_offset;
                                    pd.k_len        = k_chunks[ki].k_len;
                                    pd.accumulate_c = k_chunks[ki].accumulate_c;
                                    pd.m_offset     = m_slices[mi].m_offset;
                                    pd.m_real       = m_slices[mi].m_real;
                                    pd.m_padded     = m_slices[mi].m_padded;
                                    pd.b0           = b0;
                                    pd.b1           = b1;
                                    pd.batch_w_off  = batch_w_off;
                                    pd.seq          = seqs[ki * n_m + mi];
                                    bit->dispatches.push_back(std::move(pd));
                                }
                            }
                        }
                    }
                }

                for (auto & bucket : buckets) {
                    if (bucket.dispatches.empty()) {
                        continue;
                    }
#if defined(GGML_XDNA_HAS_XRT)
                    if (dev_ctx->unhealthy.load(std::memory_order_acquire)) {
                        for (struct ggml_tensor * op : bucket.unique_nodes) {
                            if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                                ++local_stats.ops_cpu_fallback;
                            } else {
                                saw_unrecoverable = true;
                            }
                        }
                        continue;
                    }

                    const size_t n_runs = bucket.dispatches.size();
                    if (impl_->batch_slots.size() < n_runs) {
                        impl_->batch_slots.resize(n_runs);
                    }

                    std::vector<xrt::run> active_runs;
                    xrt::runlist          rl;
                    bool                  submitted_to_hw = false;

                    try {
                        LoadedXclbin & xb = impl_->get_or_load_xclbin(bucket.xclbin_path);
                        std::vector<size_t> c_bytes_vec(n_runs, 0);
                        double total_flops = 0.0;

                        if (n_runs >= 2) {
                            rl = xrt::runlist(xb.hw_ctx);
                        }

                        for (size_t r_idx = 0; r_idx < n_runs; ++r_idx) {
                            const PreparedDispatch & pd = bucket.dispatches[r_idx];
                            const struct ggml_tensor * src0 = pd.dst->src[0];
                            const struct ggml_tensor * src1 = pd.dst->src[1];

                            xrt::kernel & krnl = impl_->get_or_load_kernel(pd.seq->seq.xclbin_path, pd.seq->seq.kernel_name);

                            size_t weight_base_offset = 0;
                            XdnaBufferContext * w_ctx = xdna_get_buffer_ctx(src0, &weight_base_offset);
                            const bool is_k_chunked    = (pd.K_total > static_cast<int64_t>(XDNA_APR_K_CHUNK));
                            const bool can_zero_copy_b = (!is_k_chunked && w_ctx && w_ctx->bo);
                            if (can_zero_copy_b) {
                                xdna_sync_buffer_if_dirty(w_ctx);
                            }

                            const int grp_a = krnl.group_id(3);
                            XdnaAStageSlot & a_slot = acquire_staged_a(
                                src1,
                                pd.k_offset,
                                pd.k_len,
                                pd.m_offset,
                                pd.m_real,
                                pd.m_padded,
                                pd.b0,
                                pd.b1,
                                grp_a);

                            const int64_t blck            = ggml_blck_size(src0->type);
                            const size_t  type_sz         = ggml_type_size(src0->type);
                            const size_t  row_chunk_bytes = (static_cast<size_t>(pd.k_len) / static_cast<size_t>(blck)) * type_sz;
                            const size_t  active_b_bytes  = static_cast<size_t>(pd.N_real) * row_chunk_bytes;
                            const size_t  stage_b_bytes   = std::max(active_b_bytes, pd.seq->seq.expected_b_bytes);
                            const size_t  c_bytes         = pd.m_padded * pd.N_padded * sizeof(float);
                            const size_t  inst_bytes      = pd.seq->seq.words.size() * sizeof(uint32_t);
                            c_bytes_vec[r_idx] = c_bytes;

                            XdnaStageRing & slot = impl_->batch_slots[r_idx];
                            slot.ensure(
                                *dev_ctx->xrt_dev,
                                krnl,
                                /*need_a=*/0,
                                can_zero_copy_b ? 0 : stage_b_bytes,
                                c_bytes,
                                inst_bytes);

                            xrt::bo * bo_b_ptr = nullptr;
                            uint64_t  addr_b   = 0;
                            if (can_zero_copy_b) {
                                bo_b_ptr = w_ctx->bo.get();
                                const uint64_t base_addr = (w_ctx->bo_dev_addr != 0)
                                    ? w_ctx->bo_dev_addr
                                    : w_ctx->bo->address();
                                addr_b = base_addr + weight_base_offset + pd.batch_w_off;
                            } else {
                                stage_weight_b_subrange(
                                    src0,
                                    w_ctx,
                                    weight_base_offset,
                                    pd.batch_w_off,
                                    pd.N_real,
                                    pd.K_total,
                                    pd.k_offset,
                                    pd.k_len,
                                    pd.seq->seq.expected_b_bytes,
                                    slot.ptr_b);
                                slot.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, stage_b_bytes, 0);
                                bo_b_ptr = &slot.bo_b;
                                addr_b   = slot.bo_b.address();
                            }

                            // Patch + validate cached per (sequence, A/B/C address); this ring slot
                            // rewrites bo_inst only when it does not already hold the stream.
                            const std::shared_ptr<const XdnaT2Patched> patched = impl_->t2_install_stream(
                                slot, *pd.seq, a_slot.bo.address(), addr_b, slot.bo_c.address(),
                                "Batch patched BD validation failed: ");

                            xrt::run run(krnl);
                            const uint32_t opcode       = 3;
                            const uint32_t n_inst_words = static_cast<uint32_t>(patched->words.size());
                            run.set_arg(0, opcode);
                            run.set_arg(1, slot.bo_inst);
                            run.set_arg(2, n_inst_words);
                            run.set_arg(3, a_slot.bo);
                            run.set_arg(4, *bo_b_ptr);
                            run.set_arg(5, slot.bo_c);

                            if (n_runs >= 2) {
                                rl.add(run);
                            }
                            active_runs.push_back(std::move(run));
                            total_flops += 2.0 * static_cast<double>(pd.m_padded) *
                                           static_cast<double>(pd.N_padded) *
                                           static_cast<double>(pd.k_len);
                        }

                        const int64_t timeout_ms = compute_timeout_from_flops(dev_ctx, total_flops);

                        if (n_runs >= 2) {
                            submitted_to_hw = true;
                            rl.execute();
                            const std::cv_status wait_st = rl.wait(std::chrono::milliseconds(timeout_ms));
                            if (wait_st == std::cv_status::timeout) {
                                const XdnaDispatchStatus fst = impl_->handle_batch_fault_recovery(
                                    bucket.unique_nodes.data(), bucket.unique_nodes.size(),
                                    hax_cpu_backend, &active_runs, &rl, bucket.xclbin_path,
                                    "XRT runlist.wait timeout", local_stats);
                                if (fst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                                    saw_fault_recovery = true;
                                } else if (fst == XdnaDispatchStatus::FAILED_UNRECOVERABLE) {
                                    saw_unrecoverable = true;
                                }
                                continue;
                            }
                            ++local_stats.runlist_batches;
                        } else {
                            submitted_to_hw = true;
                            active_runs[0].start();
                            const std::cv_status wait_st = active_runs[0].wait2(std::chrono::milliseconds(timeout_ms));
                            if (wait_st == std::cv_status::timeout) {
                                const XdnaDispatchStatus fst = impl_->handle_batch_fault_recovery(
                                    bucket.unique_nodes.data(), bucket.unique_nodes.size(),
                                    hax_cpu_backend, &active_runs, nullptr, bucket.xclbin_path,
                                    "XRT single run.wait2 timeout", local_stats);
                                if (fst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                                    saw_fault_recovery = true;
                                } else if (fst == XdnaDispatchStatus::FAILED_UNRECOVERABLE) {
                                    saw_unrecoverable = true;
                                }
                                continue;
                            }
                        }

                        for (size_t r_idx = 0; r_idx < n_runs; ++r_idx) {
                            const PreparedDispatch & pd = bucket.dispatches[r_idx];
                            XdnaStageRing & slot = impl_->batch_slots[r_idx];
                            slot.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_bytes_vec[r_idx], 0);
                            xdna_unstage_output_f32_subrange(
                                slot.ptr_c,
                                pd.dst,
                                pd.N_real,
                                static_cast<int64_t>(pd.N_padded),
                                pd.m_offset,
                                pd.m_real,
                                pd.b0,
                                pd.b1,
                                pd.accumulate_c);
                        }

                        if (n_runs >= 2) {
                            rl.reset();
                        }
                        active_runs.clear();
                        local_stats.ops_npu += static_cast<uint32_t>(bucket.unique_nodes.size());
                    } catch (const std::exception & e) {
                        if (!submitted_to_hw && n_runs >= 2) {
                            // Clean fallback to per-run execute_mul_mat if runlist setup threw before execute()
                            XDNA_LOG(LogLevel::WARN,
                                     "xrt::runlist setup failed (%s); falling back to per-run execute_mul_mat",
                                     e.what());
                            active_runs.clear();
                            try {
                                rl.reset();
                            } catch (...) {
                            }
                            for (struct ggml_tensor * op : bucket.unique_nodes) {
                                const XdnaDispatchStatus pst = impl_->execute_mul_mat_locked(
                                    op, hax_cpu_backend, /*skip_fault_inject_check=*/true);
                                if (pst == XdnaDispatchStatus::OK_NPU) {
                                    ++local_stats.ops_npu;
                                } else if (pst == XdnaDispatchStatus::OK_CPU_FALLBACK) {
                                    ++local_stats.ops_cpu_fallback;
                                } else if (pst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                                    ++local_stats.ops_fault_recovered;
                                    saw_fault_recovery = true;
                                } else {
                                    saw_unrecoverable = true;
                                }
                            }
                        } else {
                            const XdnaDispatchStatus fst = impl_->handle_batch_fault_recovery(
                                bucket.unique_nodes.data(), bucket.unique_nodes.size(),
                                hax_cpu_backend, &active_runs, (n_runs >= 2 ? &rl : nullptr),
                                bucket.xclbin_path, e.what(), local_stats);
                            if (fst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                                saw_fault_recovery = true;
                            } else if (fst == XdnaDispatchStatus::FAILED_UNRECOVERABLE) {
                                saw_unrecoverable = true;
                            }
                        }
                    } catch (...) {
                        const XdnaDispatchStatus fst = impl_->handle_batch_fault_recovery(
                            bucket.unique_nodes.data(), bucket.unique_nodes.size(),
                            hax_cpu_backend, &active_runs, (n_runs >= 2 ? &rl : nullptr),
                            bucket.xclbin_path, "unknown batch XRT exception", local_stats);
                        if (fst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                            saw_fault_recovery = true;
                        } else if (fst == XdnaDispatchStatus::FAILED_UNRECOVERABLE) {
                            saw_unrecoverable = true;
                        }
                    }
#else
                    for (struct ggml_tensor * op : bucket.unique_nodes) {
                        if (recompute_single_node_on_cpu(op, hax_cpu_backend)) {
                            ++local_stats.ops_cpu_fallback;
                        } else {
                            saw_unrecoverable = true;
                        }
                    }
#endif
                }
            }

            // Execute any MUL_MAT_ID nodes that appeared in this wave
            for (struct ggml_tensor * op : moe_ops) {
                const XdnaDispatchStatus mst = impl_->execute_mul_mat_id_locked(
                    op, hax_cpu_backend, /*skip_fault_inject_check=*/true);
                if (mst == XdnaDispatchStatus::OK_NPU) {
                    ++local_stats.ops_npu;
                } else if (mst == XdnaDispatchStatus::OK_CPU_FALLBACK) {
                    ++local_stats.ops_cpu_fallback;
                } else if (mst == XdnaDispatchStatus::RECOVERED_FROM_FAULT) {
                    ++local_stats.ops_fault_recovered;
                    saw_fault_recovery = true;
                } else {
                    saw_unrecoverable = true;
                }
            }

            wave_start = wave_end;
        }

        if (saw_unrecoverable) {
            return finish(XdnaDispatchStatus::FAILED_UNRECOVERABLE);
        }
        if (saw_fault_recovery) {
            return finish(XdnaDispatchStatus::RECOVERED_FROM_FAULT);
        }
        if (local_stats.ops_npu == 0 && local_stats.ops_cpu_fallback > 0) {
            return finish(XdnaDispatchStatus::OK_CPU_FALLBACK);
        }
        return finish(XdnaDispatchStatus::OK_NPU);
    } catch (const std::exception & e) {
        const XdnaDispatchStatus st = impl_->handle_batch_fault_recovery(
            nodes, n_nodes, hax_cpu_backend, nullptr, nullptr, impl_->active_xclbin_path,
            e.what(), local_stats);
        return finish(st);
    } catch (...) {
        const XdnaDispatchStatus st = impl_->handle_batch_fault_recovery(
            nodes, n_nodes, hax_cpu_backend, nullptr, nullptr, impl_->active_xclbin_path,
            "unknown batch exception", local_stats);
        return finish(st);
    }
}

XdnaDispatchStatus XdnaExecEngine::Impl::execute_mul_mat_id_locked(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend,
    bool                 skip_fault_inject_check) noexcept {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    if (!dev_ctx || dev_ctx->unhealthy.load(std::memory_order_acquire)) {
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    try {
        const struct ggml_tensor * src0 = dst->src[0];
        const struct ggml_tensor * src1 = dst->src[1];
        const struct ggml_tensor * ids  = dst->src[2];
        (void) src1;

        // 1. R-9 Fault-Injection Hook
        if (!skip_fault_inject_check && is_fault_injected()) {
            return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, "GGML_XDNA_INJECT_FAULT");
        }

        const int64_t K = src0->ne[0];
        // MoE has no T1 bundle path; its host-generated T2 streams are opt-in.
        if (!XdnaConfig::get().t1.allow_t2 ||
            K > static_cast<int64_t>(XDNA_APR_K_CHUNK) ||
            op_has_unsupported_scale_or_prec(dst) ||
            !is_npu_supported_weight_dtype(src0->type)) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

        const int32_t n_expert = static_cast<int32_t>(src0->ne[2]);
        const std::vector<XdnaExpertGroup> groups = xdna_group_mul_mat_id(ids, n_expert);
        if (groups.empty()) {
            // Every (slot, token) was an unused expert: nothing to dispatch, but the
            // reference contract is still a zeroed destination row per skipped id.
            // The zeroing helper only covers negative ids, so a slot holding an id
            // >= n_expert would keep stale memory; zero those rows here as well.
            xdna_zero_negative_id_rows(dst);
            xdna_zero_out_of_range_id_rows(dst);
            return XdnaDispatchStatus::OK_NPU;
        }

        const int64_t N_real   = src0->ne[1];
        const size_t  N_padded = xdna_pad_n_for_dtype(static_cast<size_t>(N_real), src0->type);

        // 2. Build/validate sequence for the largest expert group first to check .xclbin availability
        size_t max_m_real = 0;
        for (const auto & g : groups) {
            max_m_real = std::max(max_m_real, g.assignments.size());
        }

        XdnaKernelShapeKey probe_key;
        probe_key.wtype       = src0->type;
        probe_key.M_padded    = static_cast<uint32_t>(xdna_pad_m(max_m_real));
        probe_key.N_padded    = static_cast<uint32_t>(N_padded);
        probe_key.K           = static_cast<uint32_t>(K);
        probe_key.coalesce_2r = compute_q6k_coalesce_2r(src0->type, K);

        std::string err;
        bool        probe_rejected = false;
        const std::shared_ptr<const XdnaT2Seq> probe_sp = t2_sequence(probe_key, &err, &probe_rejected);
        if (!probe_sp) {
            if (probe_rejected) {
                XDNA_LOG(LogLevel::ERROR, "Static BD validation rejected MoE stream: %s; falling back to CPU",
                         err.c_str());
            }
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }
        const XdnaInstSequence & probe_seq = probe_sp->seq;

        // 3. Check .xclbin existence and XRT availability
        if (!xclbin_file_ok(probe_seq.xclbin_path) || !dev_ctx->xrt_available) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

#if defined(GGML_XDNA_HAS_XRT)
        xrt::run active_run;
        std::string current_xclbin = probe_seq.xclbin_path;
        try {
            size_t weight_base_offset = 0;
            XdnaBufferContext * w_ctx = xdna_get_buffer_ctx(src0, &weight_base_offset);
            if (w_ctx && w_ctx->bo) {
                xdna_sync_buffer_if_dirty(w_ctx);
            }
            const bool need_stage_b = !(w_ctx && w_ctx->bo);
            const size_t expert_slice_bytes = static_cast<size_t>(N_real) * src0->nb[1];

            for (const auto & group : groups) {
                if (group.assignments.empty()) {
                    continue;
                }
                const size_t M_real   = group.assignments.size();
                const size_t M_padded = xdna_pad_m(M_real);

                XdnaKernelShapeKey key;
                key.wtype       = src0->type;
                key.M_padded    = static_cast<uint32_t>(M_padded);
                key.N_padded    = static_cast<uint32_t>(N_padded);
                key.K           = static_cast<uint32_t>(K);
                key.coalesce_2r = compute_q6k_coalesce_2r(src0->type, K);

                bool                                   group_rejected = false;
                const std::shared_ptr<const XdnaT2Seq> seq_sp = t2_sequence(key, &err, &group_rejected);
                if (!seq_sp) {
                    if (group_rejected) {
                        throw std::runtime_error("MoE BD validation failed: " + err);
                    }
                    return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                        ? XdnaDispatchStatus::OK_CPU_FALLBACK
                        : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
                }
                const XdnaInstSequence & seq = seq_sp->seq;

                current_xclbin = seq.xclbin_path;
                xrt::kernel & krnl = get_or_load_kernel(seq.xclbin_path, seq.kernel_name);

                const size_t a_bytes    = M_padded * static_cast<size_t>(K) * sizeof(uint16_t);
                const size_t c_bytes    = M_padded * N_padded * sizeof(float);
                const size_t inst_bytes = seq.words.size() * sizeof(uint32_t);

                ring.ensure(
                    *dev_ctx->xrt_dev,
                    krnl,
                    a_bytes,
                    need_stage_b ? std::max(expert_slice_bytes, seq.expected_b_bytes) : 0,
                    c_bytes,
                    inst_bytes);

                xdna_gather_expert_activations_bf16(
                    src1, group, ring.ptr_a, K, static_cast<int64_t>(M_padded));
                ring.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, a_bytes, 0);

                const size_t expert_w_off = static_cast<size_t>(group.expert_id) * src0->nb[2];
                xrt::bo * bo_b_ptr = nullptr;
                uint64_t  addr_b   = 0;

                if (w_ctx && w_ctx->bo) {
                    bo_b_ptr = w_ctx->bo.get();
                    const uint64_t base_addr = (w_ctx->bo_dev_addr != 0)
                        ? w_ctx->bo_dev_addr
                        : w_ctx->bo->address();
                    addr_b = base_addr + weight_base_offset + expert_w_off;
                } else {
                    if (!src0->data) {
                        throw std::runtime_error("src0->data is null for MoE CPU weight staging");
                    }
                    const uint8_t * src_slice = static_cast<const uint8_t *>(src0->data) + expert_w_off;
                    std::memcpy(ring.ptr_b, src_slice, expert_slice_bytes);
                    if (seq.expected_b_bytes > expert_slice_bytes) {
                        std::memset(ring.ptr_b + expert_slice_bytes, 0, seq.expected_b_bytes - expert_slice_bytes);
                    }
                    const size_t sync_b = std::max(expert_slice_bytes, seq.expected_b_bytes);
                    ring.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, sync_b, 0);
                    bo_b_ptr = &ring.bo_b;
                    addr_b   = ring.bo_b.address();
                }

                const std::shared_ptr<const XdnaT2Patched> patched = t2_install_stream(
                    ring, *seq_sp, ring.bo_a.address(), addr_b, ring.bo_c.address(),
                    "MoE patched BD validation failed: ");

                active_run = xrt::run(krnl);
                const uint32_t opcode       = 3;
                const uint32_t n_inst_words = static_cast<uint32_t>(patched->words.size());
                active_run.set_arg(0, opcode);
                active_run.set_arg(1, ring.bo_inst);
                active_run.set_arg(2, n_inst_words);
                active_run.set_arg(3, ring.bo_a);
                active_run.set_arg(4, *bo_b_ptr);
                active_run.set_arg(5, ring.bo_c);
                active_run.start();

                const int64_t timeout_ms = compute_dispatch_timeout_ms(dev_ctx, M_padded, N_padded, static_cast<size_t>(K));
                const std::cv_status wait_st = active_run.wait2(std::chrono::milliseconds(timeout_ms));
                if (wait_st == std::cv_status::timeout) {
                    return handle_fault_recovery(dst, hax_cpu_backend, &active_run, seq.xclbin_path, "MoE XRT run.wait2 timeout");
                }

                ring.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, c_bytes, 0);
                xdna_scatter_expert_output_f32(
                    ring.ptr_c, dst, group, N_real, static_cast<int64_t>(N_padded));
                active_run = xrt::run();
            }

            // The grouping above drops unused (-1) slots, so their destination rows
            // were never written; the reference CPU zeroes them. Ids >= n_expert are
            // dropped the same way and must not keep stale memory either.
            xdna_zero_negative_id_rows(dst);
            xdna_zero_out_of_range_id_rows(dst);
            return XdnaDispatchStatus::OK_NPU;
        } catch (const std::exception & e) {
            return handle_fault_recovery(dst, hax_cpu_backend, &active_run, current_xclbin, e.what());
        } catch (...) {
            return handle_fault_recovery(dst, hax_cpu_backend, &active_run, current_xclbin, "unknown MoE XRT exception");
        }
#else
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
#endif
    } catch (const std::exception & e) {
        return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, e.what());
    } catch (...) {
        return handle_fault_recovery(dst, hax_cpu_backend, nullptr, active_xclbin_path, "unknown MoE exception");
    }
}

XdnaDispatchStatus XdnaExecEngine::execute_mul_mat_id(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend) noexcept {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    XdnaDeviceContext * dev_ctx = impl_->dev_ctx;
    std::unique_lock<std::mutex> dev_lk;
    if (dev_ctx) {
        dev_lk = std::unique_lock<std::mutex>(dev_ctx->exec_mu);
    }
    std::lock_guard<std::mutex> inst_lk(impl_->mu);

    const XdnaDispatchStatus st = impl_->execute_mul_mat_id_locked(dst, hax_cpu_backend);
    if (st == XdnaDispatchStatus::OK_CPU_FALLBACK) {
        xdna_stats_record_fallback(false);
    }
    return st;
}

XdnaDispatchStatus XdnaExecEngine::execute_flash_attn_ext(
    struct ggml_tensor * dst,
    ggml_backend_t       hax_cpu_backend) noexcept {
    if (!dst || !dst->src[0] || !dst->src[1] || !dst->src[2]) {
        return XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    XdnaDeviceContext * dev_ctx = impl_->dev_ctx;
    std::unique_lock<std::mutex> dev_lk;
    if (dev_ctx) {
        dev_lk = std::unique_lock<std::mutex>(dev_ctx->exec_mu);
    }
    std::lock_guard<std::mutex> inst_lk(impl_->mu);

    if (!dev_ctx || dev_ctx->unhealthy.load(std::memory_order_acquire)) {
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
    }

    try {
        // R-9 Fault-Injection Hook
        if (is_fault_injected()) {
            return impl_->handle_fault_recovery(
                dst, hax_cpu_backend, nullptr, impl_->active_xclbin_path, "GGML_XDNA_INJECT_FAULT");
        }

        if (!supports_flash_attn_shape(dst) || !dev_ctx->xrt_available) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

#if defined(GGML_XDNA_HAS_XRT)
        const struct ggml_tensor * q = dst->src[0];
        const struct ggml_tensor * k = dst->src[1];
        const struct ggml_tensor * v = dst->src[2];

        const int64_t D    = q->ne[0];
        const int64_t M    = q->ne[1];
        const int64_t H_q  = q->ne[2];
        const int64_t B    = q->ne[3];
        const int64_t KV   = k->ne[1];
        const int64_t H_kv = k->ne[2];

        // xfa_prefill.py bakes scale = 1/sqrt(D), max_bias = 0, logit_softcap = 0.
        const float scale         = ggml_get_op_params_f32(dst, 0);
        const float max_bias      = ggml_get_op_params_f32(dst, 1);
        const float logit_softcap = ggml_get_op_params_f32(dst, 2);
        const float expected_scale = 1.0f / std::sqrt(static_cast<float>(D));
        const int   causal        = classify_fa_mask(dst->src[3], M, KV);

        if (causal < 0 ||
            max_bias != 0.0f ||
            logit_softcap != 0.0f ||
            std::fabs(scale - expected_scale) > 1e-4f ||
            (KV % 32) != 0) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

        // xfa_prefill.py compiles fixed (D, Lq, Lk, causal) into the xclbin + insts.bin.
        // Lq is a multiple of cols*64 (512 on 8-col Krackan1); Lk must equal KV exactly so
        // zero-padded tail keys cannot distort softmax normalization.
        constexpr int64_t kQBlock = 512;
        const int64_t Lq_req = ((M + kQBlock - 1) / kQBlock) * kQBlock;
        const int64_t Lk_req = KV;

        std::string fa_xclbin;
        std::string fa_inst_bin;

        {
            const std::string tag = "xfa_prefill_d" + std::to_string(D) +
                                    "_lq" + std::to_string(Lq_req) +
                                    "_lk" + std::to_string(Lk_req) +
                                    "_c" + std::to_string(causal);
            const std::string cand_xb = resolve_fa_artifact_path(tag + ".xclbin");
            std::string cand_inst     = resolve_fa_artifact_path(tag + ".insts.bin");
            if (cand_inst.empty()) {
                cand_inst = resolve_fa_artifact_path(tag + ".bin");
            }
            if (!cand_xb.empty() && !cand_inst.empty()) {
                fa_xclbin   = cand_xb;
                fa_inst_bin = cand_inst;
            }
        }

        // Default artifact built by compile_kernels.sh --dtype all: D=128, Lq=512, Lk=256, causal=1.
        if (fa_xclbin.empty() && D == 128 && Lq_req == 512 && Lk_req == 256 && causal == 1) {
            const std::string cand_xb = resolve_fa_artifact_path("xfa_prefill.xclbin");
            std::string cand_inst     = resolve_fa_artifact_path("xfa_prefill.insts.bin");
            if (cand_inst.empty()) {
                cand_inst = resolve_fa_artifact_path("xfa_prefill.bin");
            }
            if (!cand_xb.empty() && !cand_inst.empty()) {
                fa_xclbin   = cand_xb;
                fa_inst_bin = cand_inst;
            }
        }

        if (fa_xclbin.empty() || fa_inst_bin.empty()) {
            return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                ? XdnaDispatchStatus::OK_CPU_FALLBACK
                : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        }

        std::vector<uint32_t> fa_words;
        {
            std::ifstream f(fa_inst_bin, std::ios::binary | std::ios::ate);
            if (!f) {
                return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                    ? XdnaDispatchStatus::OK_CPU_FALLBACK
                    : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
            }
            const std::streamsize sz = f.tellg();
            if (sz <= 0 || (sz % 4) != 0) {
                return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                    ? XdnaDispatchStatus::OK_CPU_FALLBACK
                    : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
            }
            f.seekg(0, std::ios::beg);
            fa_words.resize(static_cast<size_t>(sz) / 4);
            if (!f.read(reinterpret_cast<char *>(fa_words.data()), sz)) {
                return recompute_single_node_on_cpu(dst, hax_cpu_backend)
                    ? XdnaDispatchStatus::OK_CPU_FALLBACK
                    : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
            }
        }

        xrt::run active_run;
        try {
            const int64_t gqa_ratio = H_q / H_kv;

            xrt::kernel & krnl = impl_->get_or_load_kernel(fa_xclbin, "MLIR_AIE");

            const size_t q_bytes    = static_cast<size_t>(Lq_req) * static_cast<size_t>(D) * sizeof(uint16_t);
            const size_t kv_bytes   = 2u * static_cast<size_t>(Lk_req) * static_cast<size_t>(D) * sizeof(uint16_t);
            const size_t o_bytes    = static_cast<size_t>(Lq_req) * static_cast<size_t>(D) * sizeof(float);
            const size_t inst_bytes = fa_words.size() * sizeof(uint32_t);

            impl_->ring.ensure(*dev_ctx->xrt_dev, krnl, q_bytes, kv_bytes, o_bytes, inst_bytes);

            impl_->ring.invalidate_inst_tag(); // bo_inst no longer holds a T1/T2 stream
            std::memcpy(impl_->ring.ptr_inst, fa_words.data(), inst_bytes);
            impl_->ring.bo_inst.sync(XCL_BO_SYNC_BO_TO_DEVICE, inst_bytes, 0);

            const double fa_flops = 4.0 * static_cast<double>(Lq_req) *
                                    static_cast<double>(Lk_req) *
                                    static_cast<double>(D);
            const int64_t timeout_ms = compute_timeout_from_flops(dev_ctx, fa_flops);

            for (int64_t b = 0; b < B; ++b) {
                for (int64_t hq = 0; hq < H_q; ++hq) {
                    const int64_t hkv = hq / gqa_ratio;

                    stage_fa_tensor_bf16(q, impl_->ring.ptr_a, D, M, Lq_req, hq, b);
                    impl_->ring.bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE, q_bytes, 0);

                    uint16_t * kv_dst = reinterpret_cast<uint16_t *>(impl_->ring.ptr_b);
                    stage_fa_kv_interleaved_bf16(k, v, kv_dst, D, KV, Lk_req, hkv, b);
                    impl_->ring.bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE, kv_bytes, 0);

                    active_run = xrt::run(krnl);
                    const uint32_t opcode       = 3;
                    const uint32_t n_inst_words = static_cast<uint32_t>(fa_words.size());
                    active_run.set_arg(0, opcode);
                    active_run.set_arg(1, impl_->ring.bo_inst);
                    active_run.set_arg(2, n_inst_words);
                    active_run.set_arg(3, impl_->ring.bo_a);
                    active_run.set_arg(4, impl_->ring.bo_b);
                    active_run.set_arg(5, impl_->ring.bo_c);
                    active_run.start();

                    const std::cv_status wait_st = active_run.wait2(std::chrono::milliseconds(timeout_ms));
                    if (wait_st == std::cv_status::timeout) {
                        return impl_->handle_fault_recovery(
                            dst, hax_cpu_backend, &active_run, fa_xclbin, "K4 FA XRT run.wait2 timeout");
                    }

                    impl_->ring.bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE, o_bytes, 0);
                    unstage_fa_output_f32(impl_->ring.ptr_c, dst, D, M, hq, b);
                    active_run = xrt::run();
                }
            }

            return XdnaDispatchStatus::OK_NPU;
        } catch (const std::exception & e) {
            return impl_->handle_fault_recovery(dst, hax_cpu_backend, &active_run, fa_xclbin, e.what());
        } catch (...) {
            return impl_->handle_fault_recovery(dst, hax_cpu_backend, &active_run, fa_xclbin, "unknown K4 FA XRT exception");
        }
#else
        return recompute_single_node_on_cpu(dst, hax_cpu_backend)
            ? XdnaDispatchStatus::OK_CPU_FALLBACK
            : XdnaDispatchStatus::FAILED_UNRECOVERABLE;
#endif
    } catch (const std::exception & e) {
        return impl_->handle_fault_recovery(dst, hax_cpu_backend, nullptr, impl_->active_xclbin_path, e.what());
    } catch (...) {
        return impl_->handle_fault_recovery(dst, hax_cpu_backend, nullptr, impl_->active_xclbin_path, "unknown K4 FA exception");
    }
}

void XdnaExecEngine::synchronize() noexcept {
    XdnaDeviceContext * dev_ctx = impl_->dev_ctx;
    std::unique_lock<std::mutex> dev_lk;
    if (dev_ctx) {
        dev_lk = std::unique_lock<std::mutex>(dev_ctx->exec_mu);
    }
    std::lock_guard<std::mutex> inst_lk(impl_->mu);
    // All XRT runs/runlists are waited synchronously via wait2()/wait() before returning.
}

} // namespace xdna
