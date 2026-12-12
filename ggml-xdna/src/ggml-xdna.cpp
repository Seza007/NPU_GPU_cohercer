#include "xdna_common.hpp"
#include "xdna-coexec.hpp"
#include "ggml-xdna.h"
#if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#if defined(__has_include)
#    if __has_include(<drm/amdxdna_accel.h>)
#        include <drm/amdxdna_accel.h>
#        define GGML_XDNA_HAS_AMDXDNA_IOCTL 1
#    else
#        define GGML_XDNA_HAS_AMDXDNA_IOCTL 0
#    endif
#else
#    define GGML_XDNA_HAS_AMDXDNA_IOCTL 0
#endif

static_assert(GGML_BACKEND_API_VERSION == 2 || GGML_BACKEND_API_VERSION == 3,
              "ggml-xdna supports GGML_BACKEND_API_VERSION 2 (llama.cpp ece963f) and 3 (Inkling-era llama.cpp)");

namespace xdna {

namespace {

bool parse_env_bool(const char * val, bool default_val) noexcept {
    if (!val || val[0] == '\0') {
        return default_val;
    }
    std::string s(val);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "1" || s == "true" || s == "yes" || s == "on") {
        return true;
    }
    if (s == "0" || s == "false" || s == "no" || s == "off") {
        return false;
    }
    return default_val;
}

std::string lower_env(const char * val) {
    std::string s(val ? val : "");
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

bool parse_env_accel_mode(const char * val) noexcept {
    if (!val || val[0] == '\0') {
        return false;
    }
    std::string s(val);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s == "accel";
}

int32_t parse_env_i32(const char * val, int32_t default_val, int32_t min_val, int32_t max_val) noexcept {
    if (!val || val[0] == '\0') {
        return default_val;
    }
    char * end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) {
        return default_val;
    }
    if (parsed < min_val) {
        return min_val;
    }
    if (parsed > max_val) {
        return max_val;
    }
    return static_cast<int32_t>(parsed);
}

// V3-R2: strict non-negative integer for the N gate. Unlike parse_env_i32 this rejects
// trailing junk instead of clamping it, so a typo cannot silently change routing.
bool parse_env_min_n(const char * val, int32_t & out) noexcept {
    if (!val || val[0] == '\0') {
        return false;
    }
    errno = 0;
    char * end = nullptr;
    const long parsed = std::strtol(val, &end, 10);
    if (end == val) {
        return false;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) {
        ++end;
    }
    if (*end != '\0' || errno == ERANGE || parsed < 0 || parsed > 1048576) {
        return false;
    }
    out = static_cast<int32_t>(parsed);
    return true;
}

// Env suffixes accepted for GGML_XDNA_MIN_N_<TYPE>. These are the weight dtypes the NPU
// sequencer knows about (t1_dtype_tag) plus the T2-only q4_0/q8_0, so a profile can carry an
// override for a dtype before its T1 bundle lands.
struct MinNTypeName {
    ggml_type   type;
    const char * suffix;
};
constexpr MinNTypeName kMinNTypeNames[] = {
    { GGML_TYPE_Q4_K, "Q4_K" },
    { GGML_TYPE_Q5_K, "Q5_K" },
    { GGML_TYPE_Q6_K, "Q6_K" },
    { GGML_TYPE_Q4_0, "Q4_0" },
    { GGML_TYPE_Q8_0, "Q8_0" },
    { GGML_TYPE_BF16, "BF16" },
    { GGML_TYPE_F16,  "F16"  },
};

// Env suffixes for GGML_XDNA_T1_MAX_M_<TYPE>: the dtypes with a T1 (IRON) bundle family.
constexpr MinNTypeName kMaxMTypeNames[] = {
    { GGML_TYPE_Q4_K, "Q4K" },
    { GGML_TYPE_Q5_K, "Q5K" },
    { GGML_TYPE_Q6_K, "Q6K" },
};

size_t parse_env_size_mb(const char * val, size_t default_bytes, bool allow_zero) noexcept {
    if (!val || val[0] == '\0') {
        return default_bytes;
    }
    while (*val != '\0' && std::isspace(static_cast<unsigned char>(*val))) {
        ++val;
    }
    if (*val == '\0' || *val == '-') {
        return default_bytes;
    }
    char * end = nullptr;
    const unsigned long long mb = std::strtoull(val, &end, 10);
    if (end == val) {
        return default_bytes;
    }
    if (mb == 0 && !allow_zero) {
        return default_bytes;
    }
    if (mb > std::numeric_limits<size_t>::max() / (1024ULL * 1024ULL)) {
        return default_bytes;
    }
    return static_cast<size_t>(mb) * 1024ULL * 1024ULL;
}

size_t detect_half_system_mem_bytes() noexcept {
    constexpr size_t fallback = 8ULL * 1024 * 1024 * 1024;
    std::ifstream meminfo("/proc/meminfo");
    if (!meminfo.is_open()) {
        return fallback;
    }
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            std::istringstream iss(line.substr(9));
            size_t kb = 0;
            if (iss >> kb && kb > 0) {
                return (kb * 1024ULL) / 2ULL;
            }
            break;
        }
    }
    return fallback;
}

int32_t detect_physical_cores() noexcept {
    std::ifstream cpuinfo("/proc/cpuinfo");
    if (cpuinfo.is_open()) {
        std::set<std::pair<int, int>> cores;
        int phys_id = 0;
        int core_id = -1;
        bool has_core = false;
        std::string line;
        while (std::getline(cpuinfo, line)) {
            if (line.empty()) {
                if (has_core) {
                    cores.emplace(phys_id, core_id);
                }
                phys_id = 0;
                core_id = -1;
                has_core = false;
                continue;
            }
            if (line.rfind("physical id", 0) == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    phys_id = std::atoi(line.c_str() + pos + 1);
                }
            } else if (line.rfind("core id", 0) == 0) {
                auto pos = line.find(':');
                if (pos != std::string::npos) {
                    core_id = std::atoi(line.c_str() + pos + 1);
                    has_core = true;
                }
            }
        }
        if (has_core) {
            cores.emplace(phys_id, core_id);
        }
        if (!cores.empty()) {
            return static_cast<int32_t>(cores.size());
        }
    }
    const long online = ::sysconf(_SC_NPROCESSORS_ONLN);
    if (online > 1) {
        return static_cast<int32_t>(std::max<long>(1, online / 2));
    }
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0 ? static_cast<int32_t>(hw) : 4;
}

std::mutex g_cfg_mu;
XdnaConfig g_cfg;
bool g_cfg_initialized = false;

} // namespace

XdnaConfig XdnaConfig::from_env() {
    XdnaConfig cfg;
    cfg.disabled          = parse_env_bool(std::getenv("GGML_XDNA_DISABLE"), false);
    cfg.accel_mode        = parse_env_accel_mode(std::getenv("GGML_XDNA_MODE"));
    cfg.npu_decode        = parse_env_bool(std::getenv("GGML_XDNA_NPU_DECODE"), false);
    cfg.enable_repack     = parse_env_bool(std::getenv("GGML_XDNA_ENABLE_REPACK"), false);
    cfg.inject_fault      = parse_env_bool(std::getenv("GGML_XDNA_INJECT_FAULT"), false);
    cfg.enable_fa         = parse_env_bool(std::getenv("GGML_XDNA_ENABLE_FA"), false);
    cfg.min_batch         = parse_env_i32(std::getenv("GGML_XDNA_MIN_BATCH"), XDNA_DEFAULT_MIN_BATCH, 1, 1048576);
    cfg.log_level         = parse_env_i32(std::getenv("GGML_XDNA_LOG_LEVEL"), 2, 0, 4);
    cfg.cpu_threads       = parse_env_i32(std::getenv("GGML_XDNA_THREADS"), 0, 0, 1024);
    cfg.mem_reserve_bytes = parse_env_size_mb(std::getenv("GGML_XDNA_MEM_RESERVE_MB"), XDNA_DEFAULT_MEM_RESERVE, true);

    // V3-R2: N-aware ACCEL gate. Default 0 = disabled, so routing is unchanged unless opted in.
    // N is the weight row count / output width (src0->ne[1]) of a MUL_MAT.
    if (const char * v = std::getenv("GGML_XDNA_MIN_N")) {
        if (v[0] != '\0') {
            int32_t parsed = 0;
            if (parse_env_min_n(v, parsed)) {
                cfg.min_n = parsed;
            } else if (cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
                // Not XDNA_LOG: XdnaConfig::get() holds g_cfg_mu while it runs from_env().
                std::fprintf(stderr,
                             "[ggml-xdna] invalid GGML_XDNA_MIN_N '%s' (expected 0..1048576); N gate disabled\n",
                             v);
            }
        }
    }
    for (const MinNTypeName & e : kMinNTypeNames) {
        const std::string name = std::string("GGML_XDNA_MIN_N_") + e.suffix;
        const char * v = std::getenv(name.c_str());
        if (!v || v[0] == '\0') {
            continue;
        }
        int32_t parsed = 0;
        if (!parse_env_min_n(v, parsed)) {
            if (cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
                std::fprintf(stderr,
                             "[ggml-xdna] invalid %s '%s' (expected 0..1048576); override ignored\n",
                             name.c_str(), v);
            }
            continue;
        }
        if (cfg.min_n_override_count >=
            static_cast<int32_t>(sizeof(cfg.min_n_overrides) / sizeof(cfg.min_n_overrides[0]))) {
            if (cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
                std::fprintf(stderr, "[ggml-xdna] too many GGML_XDNA_MIN_N_<TYPE> overrides; ignoring %s\n",
                             name.c_str());
            }
            continue;
        }
        XdnaMinNOverride & o = cfg.min_n_overrides[cfg.min_n_override_count++];
        o.type  = e.type;
        o.min_n = parsed;
    }

    // Max-M gate: refuse NPU admission when M (token rows) exceeds the limit; 0 = no limit.
    if (const char * v = std::getenv("GGML_XDNA_T1_MAX_M")) {
        if (v[0] != '\0') {
            int32_t parsed = 0;
            if (parse_env_min_n(v, parsed)) {
                cfg.max_m = parsed;
            } else if (cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
                std::fprintf(stderr,
                             "[ggml-xdna] invalid GGML_XDNA_T1_MAX_M '%s' (expected 0..1048576); M gate disabled\n",
                             v);
            }
        }
    }
    for (const MinNTypeName & e : kMaxMTypeNames) {
        const std::string name = std::string("GGML_XDNA_T1_MAX_M_") + e.suffix;
        const char * v = std::getenv(name.c_str());
        if (!v || v[0] == '\0') {
            continue;
        }
        int32_t parsed = 0;
        if (!parse_env_min_n(v, parsed)) {
            if (cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
                std::fprintf(stderr,
                             "[ggml-xdna] invalid %s '%s' (expected 0..1048576); override ignored\n",
                             name.c_str(), v);
            }
            continue;
        }
        XdnaMaxMOverride & o = cfg.max_m_overrides[cfg.max_m_override_count++];
        o.type  = e.type;
        o.max_m = parsed;
    }

    cfg.max_mem_bytes = parse_env_size_mb(std::getenv("GGML_XDNA_MAX_MEM_MB"), 0, false);
    if (cfg.max_mem_bytes == 0) {
        cfg.max_mem_bytes = detect_half_system_mem_bytes();
    }

    const char * cache_env = std::getenv("GGML_XDNA_CACHE_DIR");
    if (cache_env && cache_env[0] != '\0') {
        cfg.cache_dir = cache_env;
    } else {
        const char * home = std::getenv("HOME");
        if (home && home[0] != '\0') {
            cfg.cache_dir = std::string(home) + "/.cache/ggml-xdna";
        } else {
            cfg.cache_dir = "/tmp/ggml-xdna-cache";
        }
    }

    const char * xclbin_env = std::getenv("GGML_XDNA_XCLBIN_DIR");
    if (xclbin_env && xclbin_env[0] != '\0') {
        cfg.xclbin_dir = xclbin_env;
    }

    XdnaT1Config & t1 = cfg.t1;
    std::string profile = lower_env(std::getenv("GGML_XDNA_PROFILE"));
    if (profile.empty()) {
        profile = "auto";
    }
    if (profile != "auto" && profile != "off" && profile != "qwen38-27b" && profile != "qwen35-9b" &&
        profile != "qwen25-1.5b" && profile != "inkling2-mini") {
        if (cfg.accel_mode && cfg.log_level >= static_cast<int32_t>(LogLevel::WARN)) {
            // Not XDNA_LOG: XdnaConfig::get() holds g_cfg_mu while it runs from_env().
            std::fprintf(stderr, "[ggml-xdna] unknown GGML_XDNA_PROFILE '%s'; using 'auto'\n", profile.c_str());
        }
        profile = "auto";
    }
    t1.profile = profile;
    const bool named_profile = profile != "auto" && profile != "off";
    t1.fast_math = parse_env_bool(std::getenv("GGML_XDNA_FAST_MATH"), named_profile);
    t1.allow_t2  = parse_env_bool(std::getenv("GGML_XDNA_ALLOW_T2"), false);
    t1.stats     = parse_env_bool(std::getenv("GGML_XDNA_STATS"), false);

    // D5=0: ACCEL keeps rejecting MUL_MAT_ID unless explicitly opted in. The opt-in
    // T2 MoE path (GGML_XDNA_ALLOW_T2=1) implies the claim so existing T2 runs work.
    cfg.claim_mul_mat_id = parse_env_bool(std::getenv("GGML_XDNA_CLAIM_MUL_MAT_ID"), false);
    if (t1.allow_t2) {
        cfg.claim_mul_mat_id = true;
    }
    if (const char * v = std::getenv("GGML_XDNA_PROFILE_DIR")) {
        t1.profile_dir = v;
    }
    if (const char * v = std::getenv("GGML_XDNA_STATS_OUT")) {
        t1.stats_out = v;
    }

    // One INFO line when the N gate is active; silent at the default (disabled) so existing
    // logs and default routing stay byte-identical.
    if (cfg.min_n_enabled() && cfg.log_level >= static_cast<int32_t>(LogLevel::INFO)) {
        std::string line = "ACCEL N gate: MUL_MAT needs N >= " + std::to_string(cfg.min_n) + " (default)";
        for (int32_t i = 0; i < cfg.min_n_override_count; ++i) {
            const XdnaMinNOverride & o = cfg.min_n_overrides[i];
            const char * suffix = "?";
            for (const MinNTypeName & e : kMinNTypeNames) {
                if (e.type == o.type) {
                    suffix = e.suffix;
                    break;
                }
            }
            line += i == 0 ? "; overrides:" : ",";
            line += " ";
            line += suffix;
            line += "=";
            line += std::to_string(o.min_n);
        }
        std::fprintf(stderr, "[ggml-xdna] INFO %s\n", line.c_str());
    }

    if (cfg.max_m_enabled() && cfg.log_level >= static_cast<int32_t>(LogLevel::INFO)) {
        std::string line = "ACCEL M gate: MUL_MAT goes to CPU when M > " + std::to_string(cfg.max_m) + " (default; 0 = no limit)";
        for (int32_t i = 0; i < cfg.max_m_override_count; ++i) {
            const XdnaMaxMOverride & o = cfg.max_m_overrides[i];
            const char * suffix = "?";
            for (const MinNTypeName & e : kMaxMTypeNames) {
                if (e.type == o.type) {
                    suffix = e.suffix;
                    break;
                }
            }
            line += i == 0 ? "; overrides:" : ",";
            line += " ";
            line += suffix;
            line += "=";
            line += std::to_string(o.max_m);
        }
        std::fprintf(stderr, "[ggml-xdna] INFO %s\n", line.c_str());
    }

    return cfg;
}

const XdnaConfig & XdnaConfig::get() {
    std::lock_guard<std::mutex> lk(g_cfg_mu);
    if (!g_cfg_initialized) {
        g_cfg = XdnaConfig::from_env();
        g_cfg_initialized = true;
    }
    return g_cfg;
}

void XdnaConfig::reload_from_env() {
    std::lock_guard<std::mutex> lk(g_cfg_mu);
    g_cfg = XdnaConfig::from_env();
    g_cfg_initialized = true;
}

} // namespace xdna

// ============================================================================
// Internal Backend / Registry / Device Structures (ABI v2)
// ============================================================================

namespace {

struct XdnaBackendContext {
    xdna::XdnaDeviceContext *             dev_ctx           = nullptr;
    ggml_backend_t                        hax_cpu_backend   = nullptr;
    ggml_backend_set_n_threads_t          cpu_set_n_threads = nullptr;
    ggml_backend_set_abort_callback_t     cpu_set_abort_cb  = nullptr;
    std::unique_ptr<xdna::XdnaExecEngine> exec_engine;
    std::unique_ptr<xdna::v2::CoEngine>   co;
    std::unique_ptr<xdna::v2::SplitTable> split_table;
    bool                                  v2_init_done      = false;
};

struct XdnaRegistryState {
    std::mutex                                          mu;
    bool                                                initialized = false;
    std::vector<std::unique_ptr<xdna::XdnaDeviceContext>> dev_ctxs;
    std::vector<std::unique_ptr<ggml_backend_device>>   devices;
};

XdnaRegistryState & get_registry_state() {
    static XdnaRegistryState state;
    return state;
}

ggml_guid_t ggml_backend_xdna_guid() {
    static ggml_guid guid = {
        0x7a, 0x44, 0x4e, 0x41, 0x32, 0x58, 0x44, 0x4e,
        0x41, 0x5f, 0x41, 0x49, 0x45, 0x32, 0x50, 0x01
    };
    return &guid;
}

int64_t compute_effective_batch(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return 0;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        if (!op->src[1]) {
            return 0;
        }
        return op->src[1]->ne[1] * op->src[1]->ne[2] * op->src[1]->ne[3];
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        if (!op->src[2]) {
            return 0;
        }
        return op->src[2]->ne[0] * op->src[2]->ne[1];
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        if (!op->src[0]) {
            return 0;
        }
        return op->src[0]->ne[1] * op->src[0]->ne[3];
    }
    return 0;
}

// ACCEL prefill/decode split: MUL_MAT is gated on the token rows M = src1->ne[1] alone, so a
// single-token decode with many heads (ne[2] >= min_batch) never leaves Vulkan/CPU and the KV
// cache / recurrent state ops stay where llama.cpp put them.
int64_t compute_accel_batch(const struct ggml_tensor * op) noexcept {
    if (op && op->op == GGML_OP_MUL_MAT) {
        return op->src[1] ? op->src[1]->ne[1] : 0;
    }
    return compute_effective_batch(op);
}

bool is_xdna_buft(ggml_backend_buffer_type_t buft) noexcept {
    return xdna::xdna_is_xdna_host_buft(buft) || xdna::xdna_is_xdna_excl_buft(buft);
}

bool is_cpu_repack_buffer(ggml_backend_buffer_t buf) noexcept {
    if (!buf) {
        return false;
    }
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    if (!buft) {
        return false;
    }
    const char * name = ggml_backend_buft_name(buft);
    return name != nullptr && std::strcmp(name, "CPU_REPACK") == 0;
}

bool tensor_has_xdna_buffer(const struct ggml_tensor * t) noexcept {
    for (int depth = 0; t != nullptr && depth < 16; ++depth, t = t->view_src) {
        if (t->buffer && t->buffer->buft && is_xdna_buft(t->buffer->buft)) {
            return true;
        }
    }
    return false;
}

bool op_has_preallocated_xdna_tensor(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return false;
    }
    if (tensor_has_xdna_buffer(op)) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (tensor_has_xdna_buffer(op->src[i])) {
            return true;
        }
    }
    return false;
}

// R-6: Negative foreign-weight exclusion for IGPU mode.
// Scans t and its view_src chain; returns true if any tensor has a non-NULL WEIGHTS
// buffer whose buft is neither XDNA_Host nor XDNA_Excl.
bool tensor_has_foreign_weight_buffer(const struct ggml_tensor * t) noexcept {
    for (int depth = 0; t != nullptr && depth < 16; ++depth, t = t->view_src) {
        ggml_backend_buffer_t buf = t->buffer;
        if (buf != nullptr &&
            ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            if (!is_xdna_buft(buft)) {
                return true;
            }
        }
    }
    return false;
}

bool op_has_foreign_weight_buffer(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return false;
    }
    if (tensor_has_foreign_weight_buffer(op)) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (tensor_has_foreign_weight_buffer(op->src[i])) {
            return true;
        }
    }
    return false;
}

bool tensor_nonnull_buffers_are_native_host(const struct ggml_tensor * t) noexcept {
    for (int depth = 0; t != nullptr && depth < 16; ++depth, t = t->view_src) {
        if (t->buffer != nullptr) {
            if (!ggml_backend_buffer_is_host(t->buffer) || is_cpu_repack_buffer(t->buffer)) {
                return false;
            }
        }
    }
    return true;
}

bool all_nonnull_buffers_are_host(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return false;
    }
    if (!tensor_nonnull_buffers_are_native_host(op)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (!tensor_nonnull_buffers_are_native_host(op->src[i])) {
            return false;
        }
    }
    return true;
}

bool tensor_aliases_any_in_batch(
    const struct ggml_tensor *                 t,
    const std::vector<struct ggml_tensor *> &  batch) noexcept {
    for (int depth = 0; t != nullptr && depth < 16; ++depth, t = t->view_src) {
        for (const struct ggml_tensor * prev : batch) {
            if (t == prev) {
                return true;
            }
            if (prev->view_src != nullptr && t == prev->view_src) {
                return true;
            }
        }
    }
    return false;
}

bool node_depends_on_pending_batch(
    const struct ggml_tensor *                 node,
    const std::vector<struct ggml_tensor *> &  batch) noexcept {
    if (!node || batch.empty()) {
        return false;
    }
    return tensor_aliases_any_in_batch(node->src[0], batch) ||
           tensor_aliases_any_in_batch(node->src[1], batch);
}

ggml_backend_dev_t get_hax_cpu_device() noexcept {
    return ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
}

bool hax_supports_op(const struct ggml_tensor * op) noexcept {
    if (!all_nonnull_buffers_are_host(op)) {
        return false;
    }
    ggml_backend_dev_t cpu_dev = get_hax_cpu_device();
    if (!cpu_dev) {
        return false;
    }
    return ggml_backend_dev_supports_op(cpu_dev, op);
}

bool read_proc_mem_available_bytes(size_t & out_bytes) noexcept {
    try {
        std::ifstream meminfo("/proc/meminfo");
        if (!meminfo.is_open()) {
            return false;
        }
        std::string line;
        while (std::getline(meminfo, line)) {
            if (line.rfind("MemAvailable:", 0) == 0) {
                std::istringstream iss(line.substr(13));
                size_t kb = 0;
                if (iss >> kb) {
                    out_bytes = kb * 1024ULL;
                    return true;
                }
                return false;
            }
        }
        return false;
    } catch (...) {
        return false;
    }
}

void query_device_memory(
    const xdna::XdnaDeviceContext * ctx,
    size_t *                        free_mem,
    size_t *                        total_mem) noexcept {
    const auto & cfg = xdna::XdnaConfig::get();
    const size_t total = ctx ? ctx->total_mem_bytes : cfg.max_mem_bytes;
    const size_t used  = ctx ? ctx->allocated_bytes.load(std::memory_order_relaxed) : 0;
    if (total_mem) {
        *total_mem = total;
    }
    if (free_mem) {
        const size_t cap_remaining = (total > used) ? (total - used) : 0;
        size_t mem_avail = 0;
        if (read_proc_mem_available_bytes(mem_avail)) {
            const size_t avail_after_reserve =
                (mem_avail > cfg.mem_reserve_bytes) ? (mem_avail - cfg.mem_reserve_bytes) : 0;
            *free_mem = std::min(avail_after_reserve, cap_remaining);
        } else {
            *free_mem = cap_remaining;
        }
    }
}

void sync_tensor_if_xdna_dirty(const struct ggml_tensor * t) noexcept {
    if (!t) {
        return;
    }
    xdna::XdnaBufferContext * buf_ctx = xdna::xdna_get_buffer_ctx(t, nullptr);
    if (buf_ctx) {
        xdna::xdna_sync_buffer_if_dirty(buf_ctx);
    }
}

void sync_dirty_weights_in_graph(const struct ggml_cgraph * cgraph) noexcept {
    if (!cgraph) {
        return;
    }
    if (cgraph->leafs && cgraph->n_leafs > 0) {
        for (int i = 0; i < cgraph->n_leafs; ++i) {
            sync_tensor_if_xdna_dirty(cgraph->leafs[i]);
        }
    }
    if (cgraph->nodes && cgraph->n_nodes > 0) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const struct ggml_tensor * node = cgraph->nodes[i];
            if (!node) {
                continue;
            }
            sync_tensor_if_xdna_dirty(node);
            sync_tensor_if_xdna_dirty(node->view_src);
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                sync_tensor_if_xdna_dirty(node->src[s]);
            }
        }
    }
}

void query_amdxdna_device_metadata(const std::string & node, xdna::XdnaDeviceContext & ctx) noexcept {
#if GGML_XDNA_HAS_AMDXDNA_IOCTL
    const int fd = ::open(node.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        return;
    }

    struct amdxdna_drm_query_aie_metadata aie_meta = {};
    struct amdxdna_drm_get_info info = {};
    info.param       = DRM_AMDXDNA_QUERY_AIE_METADATA;
    info.buffer_size = sizeof(aie_meta);
    info.buffer      = reinterpret_cast<uintptr_t>(&aie_meta);
    if (::ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &info) == 0) {
        if (aie_meta.cols > 0) {
            ctx.num_cols = aie_meta.cols;
        }
        if (aie_meta.core.row_count > 0) {
            ctx.num_rows = aie_meta.core.row_count;
        } else if (aie_meta.rows > 0) {
            ctx.num_rows = aie_meta.rows;
        }
    }

    struct amdxdna_drm_query_clock_metadata clk_meta = {};
    struct amdxdna_drm_get_info clk_info = {};
    clk_info.param       = DRM_AMDXDNA_QUERY_CLOCK_METADATA;
    clk_info.buffer_size = sizeof(clk_meta);
    clk_info.buffer      = reinterpret_cast<uintptr_t>(&clk_meta);
    if (::ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &clk_info) == 0) {
        if (clk_meta.mp_npu_clock.freq_mhz > 0) {
            ctx.aie_mhz = clk_meta.mp_npu_clock.freq_mhz;
        }
        if (clk_meta.h_clock.freq_mhz > 0) {
            ctx.hclock_mhz = clk_meta.h_clock.freq_mhz;
        }
    }

    ::close(fd);
#else
    (void) node;
    (void) ctx;
#endif
}

// ============================================================================
// Backend Instance Interface (ggml_backend_i)
// ============================================================================

const char * ggml_backend_xdna_get_name(ggml_backend_t backend) {
    auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
    return bctx && bctx->dev_ctx ? bctx->dev_ctx->name.c_str() : "XDNA0";
}

void ggml_backend_xdna_free(ggml_backend_t backend) {
    if (!backend) {
        return;
    }
    auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
    if (bctx) {
        bctx->co.reset();
        bctx->split_table.reset();
        bctx->exec_engine.reset();
        if (bctx->hax_cpu_backend) {
            ggml_backend_free(bctx->hax_cpu_backend);
            bctx->hax_cpu_backend = nullptr;
        }
        if (bctx->dev_ctx) {
            bctx->dev_ctx->active_instances.fetch_sub(1, std::memory_order_acq_rel);
        }
        delete bctx;
    }
    delete backend;
    xdna::xdna_stats_dump();
}

void ggml_backend_xdna_synchronize(ggml_backend_t backend) {
    if (!backend) {
        return;
    }
    auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
    if (bctx && bctx->exec_engine) {
        bctx->exec_engine->synchronize();
    }
}

enum ggml_status ggml_backend_xdna_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) noexcept {
    try {
        if (!backend || !cgraph) {
            return GGML_STATUS_FAILED;
        }
        auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
        if (!bctx || !bctx->dev_ctx || !bctx->hax_cpu_backend || !bctx->exec_engine) {
            return GGML_STATUS_FAILED;
        }

        const auto & cfg = xdna::XdnaConfig::get();
        xdna::XdnaDeviceContext * dev_ctx = bctx->dev_ctx;

        // R-3: One-time whole-buffer sync for any dirty XDNA_Host weight buffers (e.g. file->read_raw)
        sync_dirty_weights_in_graph(cgraph);

        const int64_t threshold = cfg.npu_decode ? 1 : static_cast<int64_t>(cfg.min_batch);

        // Runs the HAX CPU graph for [start, end).
        //
        // A MUL_MAT_ID / ADD_ID has its ids read live, and an ADD_ID also has its
        // bias copied, so neither may be touched before every earlier node of the
        // run has computed. The run is walked in order: at each id consumer the
        // not-yet-computed segment before it is dispatched first, so the ids and
        // bias it reads are the values its producers just wrote. That node is then
        // rewritten if any id is out of range, dispatched, and (MUL_MAT_ID) its
        // placeholder rows are zeroed before any later node can read them. A run
        // with no id consumer is a single dispatch and allocates nothing.
        //
        // Patching is never optional: stock ggml-cpu indexes a MUL_MAT_ID row table
        // with the raw id (its guarding assert is compiled out under -DNDEBUG), and
        // neither tree bounds an ADD_ID id against its bias rows. A consumer whose
        // ids cannot be rewritten fails the compute instead of reaching a CPU raw.
        auto flush_hax = [&](int start, int end) -> enum ggml_status {
            if (start < 0 || start >= end) {
                return GGML_STATUS_SUCCESS;
            }
            struct ggml_cgraph sub = *cgraph;
#if defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
            // Linked ggml-cpu natively handles -1 expert ids in MUL_MAT_ID and ADD_ID;
            // dispatch the entire HAX run in a single call with no graph splits.
            sub.nodes   = cgraph->nodes + start;
            sub.n_nodes = end - start;
            return ggml_backend_graph_compute(bctx->hax_cpu_backend, &sub);
#else
            int cursor = start; // first node of the run not yet computed

            // Dispatches [cursor, upto). Returns false on a failed compute.
            const auto compute_upto = [&](int upto, enum ggml_status * st) -> bool {
                if (cursor >= upto) {
                    return true;
                }
                sub.nodes   = cgraph->nodes + cursor;
                sub.n_nodes = upto - cursor;
                *st = ggml_backend_graph_compute(bctx->hax_cpu_backend, &sub);
                cursor = upto;
                return *st == GGML_STATUS_SUCCESS;
            };

            for (int i = start; i < end; ++i) {
                struct ggml_tensor * node = cgraph->nodes[i];
                if (node == nullptr ||
                    (node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_ADD_ID)) {
                    continue; // no ids: accumulates into the pending segment
                }
                // The producers of this node's ids and bias are earlier in the run,
                // so compute the segment up to here before reading either.
                enum ggml_status st = GGML_STATUS_SUCCESS;
                if (!compute_upto(i, &st)) {
                    return st;
                }
                xdna::XdnaCpuIdPatcher patcher;
                if (!patcher.prepare(node)) {
                    XDNA_LOG(xdna::LogLevel::ERROR,
                             "cannot bound the ids of %s for the CPU fallback; failing the graph",
                             ggml_op_name(node->op));
                    return GGML_STATUS_FAILED;
                }
                if (!patcher.any_patched()) {
                    // Nothing to rewrite: let it accumulate into the next segment.
                    continue;
                }
                struct ggml_tensor * one[1] = { patcher.node() };
                sub.nodes   = one;
                sub.n_nodes = 1;
                st = ggml_backend_graph_compute(bctx->hax_cpu_backend, &sub);
                if (st != GGML_STATUS_SUCCESS) {
                    return st;
                }
                cursor = i + 1;
                // The substituted rows hold a placeholder expert. Zero them now,
                // before any later node of the run can read them.
                patcher.zero_skipped_rows();
            }
            enum ggml_status st = GGML_STATUS_SUCCESS;
            if (!compute_upto(end, &st)) {
                return st;
            }
            return GGML_STATUS_SUCCESS;
#endif
        };

        std::vector<struct ggml_tensor *> mm_batch;
        mm_batch.reserve(8);

        auto flush_mm_batch = [&]() -> bool {
            if (mm_batch.empty()) {
                return true;
            }
            if (!bctx->v2_init_done) {
                bctx->v2_init_done = true;
                const xdna::v2::CoexecConfig v2_cfg = xdna::v2::coexec_config_from_env();
                if (v2_cfg.mode != xdna::v2::CoexecConfig::Mode::OFF) {
                    if (v2_cfg.mode == xdna::v2::CoexecConfig::Mode::CPU) {
                        bctx->co = xdna::v2::make_cpu_coengine(v2_cfg.cpu_threads);
                        if (!bctx->co) {
                            XDNA_LOG(xdna::LogLevel::WARN,
                                     "v2 coexec: cpu co-engine unavailable; running as off");
                        }
                    } else if (v2_cfg.mode == xdna::v2::CoexecConfig::Mode::VULKAN) {
                        bctx->co = xdna::v2::make_vk_coengine(v2_cfg);
                        if (!bctx->co) {
                            XDNA_LOG(xdna::LogLevel::WARN,
                                     "v2 coexec: vulkan co-engine unavailable; running as off");
                        }
                    }
                    if (bctx->co) {
                        bctx->split_table = std::make_unique<xdna::v2::SplitTable>();
                        if (!v2_cfg.split_table_path.empty()) {
                            std::ifstream f(v2_cfg.split_table_path);
                            if (!f) {
                                XDNA_LOG(xdna::LogLevel::WARN,
                                         "v2 coexec: cannot open split table '%s'; running all-NPU",
                                         v2_cfg.split_table_path.c_str());
                            } else {
                                std::ostringstream ss;
                                ss << f.rdbuf();
                                std::string err;
                                if (!bctx->split_table->load_tsv(ss.str(), &err)) {
                                    XDNA_LOG(xdna::LogLevel::WARN,
                                             "v2 coexec: invalid split table '%s' (%s); running all-NPU",
                                             v2_cfg.split_table_path.c_str(), err.c_str());
                                }
                            }
                        }
                        xdna::xdna_stats_set_v2_mode(bctx->co->name());
                    }
                }
            }
            const xdna::XdnaDispatchStatus dst_st = bctx->exec_engine->execute_mul_mat_batch(
                mm_batch.data(),
                mm_batch.size(),
                bctx->hax_cpu_backend,
                nullptr,
                bctx->co.get(),
                bctx->split_table.get());
            mm_batch.clear();
            return dst_st != xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE;
        };

        int hax_run_start = -1;

        for (int i = 0; i < cgraph->n_nodes; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];

            enum class NodeRoute : uint8_t {
                HAX_OR_SKIP = 0,
                NPU_MUL_MAT,
                NPU_MUL_MAT_ID,
                NPU_FLASH_ATTN,
            };
            NodeRoute route = NodeRoute::HAX_OR_SKIP;

            if (node != nullptr &&
                !cfg.disabled &&
                !dev_ctx->unhealthy.load(std::memory_order_acquire) &&
                ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0)) {
                const int64_t M = cfg.accel_mode ? compute_accel_batch(node) : compute_effective_batch(node);
                bool no_npu_kernel = false;
                if (node->op == GGML_OP_MUL_MAT) {
                    // V3-R2: the N gate is enforced here rather than in supports_op. A small-N
                    // node is still claimed by XDNA (see the ACCEL rationale in
                    // ggml_backend_xdna_device_supports_op) so the scheduler cannot hand its
                    // host-resident weight to Vulkan; it stays in this partition, falls through
                    // to NodeRoute::HAX_OR_SKIP and runs on the in-process HAX CPU backend
                    // straight from XDNA_Host weights. Enforcing the gate in supports_op instead
                    // would let the op_offload pass copy that weight into Vulkan compute buffers.
                    const bool hadamard = ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD;
                    const bool n_gated  = !hadamard && M >= threshold &&
                                          xdna::mul_mat_n_below_gate(cfg, node);
                    // Max-M gate (GGML_XDNA_T1_MAX_M[_<TYPE>]): same HAX-CPU treatment as the N
                    // gate, for prefill-sized M where the dequant-bound NPU kernel loses to CPU.
                    // The gate compares src1->ne[1] (rows per matmul), not the batch product M,
                    // so batch axes alone never push a small-M matmul onto HAX.
                    const bool m_gated  = !hadamard && M >= threshold && !n_gated &&
                                          node->src[1] != nullptr &&
                                          xdna::mul_mat_m_above_gate(cfg, node, node->src[1]->ne[1]);
                    if (!hadamard &&
                        M >= threshold &&
                        !n_gated &&
                        !m_gated &&
                        bctx->exec_engine->supports_mul_mat_shape(node, &no_npu_kernel)) {
                        route = NodeRoute::NPU_MUL_MAT;
                    }
                    if (no_npu_kernel) {
                        // In T1 mode no_npu_kernel is the documented "no bundle" CPU fallback.
                        xdna::xdna_stats_record_fallback(cfg.accel_mode && cfg.t1.profile != "off");
                    } else if (n_gated || m_gated) {
                        // An N-gated node runs on HAX by policy, not for lack of a bundle, so it
                        // counts as cpu_fallbacks_other. Only reachable with GGML_XDNA_MIN_N / GGML_XDNA_T1_MAX_M set,
                        // so the default stats JSON is unchanged.
                        xdna::xdna_stats_record_fallback(false);
                    }
                } else if (node->op == GGML_OP_MUL_MAT_ID) {
                    if (M >= threshold && bctx->exec_engine->supports_mul_mat_shape(node, &no_npu_kernel)) {
                        route = NodeRoute::NPU_MUL_MAT_ID;
                    }
                    if (no_npu_kernel) {
                        xdna::xdna_stats_record_fallback(false);
                    }
                } else if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                    if (cfg.enable_fa &&
                        M >= threshold &&
                        bctx->exec_engine->supports_flash_attn_shape(node)) {
                        route = NodeRoute::NPU_FLASH_ATTN;
                    }
                }
            }

            if (route == NodeRoute::NPU_MUL_MAT) {
                if (hax_run_start >= 0) {
                    const enum ggml_status hax_st = flush_hax(hax_run_start, i);
                    hax_run_start = -1;
                    if (hax_st != GGML_STATUS_SUCCESS) {
                        return hax_st;
                    }
                }
                if (node_depends_on_pending_batch(node, mm_batch)) {
                    if (!flush_mm_batch()) {
                        return GGML_STATUS_FAILED;
                    }
                }
                mm_batch.push_back(node);
            } else if (route == NodeRoute::NPU_MUL_MAT_ID || route == NodeRoute::NPU_FLASH_ATTN) {
                if (!flush_mm_batch()) {
                    return GGML_STATUS_FAILED;
                }
                if (hax_run_start >= 0) {
                    const enum ggml_status hax_st = flush_hax(hax_run_start, i);
                    hax_run_start = -1;
                    if (hax_st != GGML_STATUS_SUCCESS) {
                        return hax_st;
                    }
                }
                const xdna::XdnaDispatchStatus dst_st =
                    (route == NodeRoute::NPU_MUL_MAT_ID)
                        ? bctx->exec_engine->execute_mul_mat_id(node, bctx->hax_cpu_backend)
                        : bctx->exec_engine->execute_flash_attn_ext(node, bctx->hax_cpu_backend);
                if (dst_st == xdna::XdnaDispatchStatus::FAILED_UNRECOVERABLE) {
                    return GGML_STATUS_FAILED;
                }
            } else {
                if (!flush_mm_batch()) {
                    return GGML_STATUS_FAILED;
                }
                if (hax_run_start < 0) {
                    hax_run_start = i;
                }
            }
        }

        if (!flush_mm_batch()) {
            return GGML_STATUS_FAILED;
        }
        if (hax_run_start >= 0) {
            const enum ggml_status hax_st = flush_hax(hax_run_start, cgraph->n_nodes);
            if (hax_st != GGML_STATUS_SUCCESS) {
                return hax_st;
            }
        }

        return GGML_STATUS_SUCCESS;
    } catch (const std::exception & e) {
        XDNA_LOG(xdna::LogLevel::ERROR, "Unhandled exception in graph_compute: %s", e.what());
        return GGML_STATUS_FAILED;
    } catch (...) {
        XDNA_LOG(xdna::LogLevel::ERROR, "Unknown exception in graph_compute");
        return GGML_STATUS_FAILED;
    }
}

void ggml_backend_xdna_set_n_threads(ggml_backend_t backend, int n_threads) {
    if (!ggml_backend_is_xdna(backend) || n_threads <= 0) {
        return;
    }
    auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
    if (bctx && bctx->hax_cpu_backend && bctx->cpu_set_n_threads) {
        bctx->cpu_set_n_threads(bctx->hax_cpu_backend, n_threads);
    }
}

void ggml_backend_xdna_set_abort_callback(
    ggml_backend_t      backend,
    ggml_abort_callback abort_callback,
    void *              abort_callback_data) {
    if (!ggml_backend_is_xdna(backend)) {
        return;
    }
    auto * bctx = static_cast<XdnaBackendContext *>(backend->context);
    if (bctx && bctx->hax_cpu_backend && bctx->cpu_set_abort_cb) {
        bctx->cpu_set_abort_cb(bctx->hax_cpu_backend, abort_callback, abort_callback_data);
    }
}

const struct ggml_backend_i ggml_backend_xdna_i = {
    /* .get_name           = */ ggml_backend_xdna_get_name,
    /* .free               = */ ggml_backend_xdna_free,
    /* .set_tensor_async   = */ nullptr,
    /* .get_tensor_async   = */ nullptr,
    /* .set_tensor_2d_async= */ nullptr,
    /* .get_tensor_2d_async= */ nullptr,
    /* .cpy_tensor_async   = */ nullptr,
    /* .synchronize        = */ ggml_backend_xdna_synchronize,
    /* .graph_plan_create  = */ nullptr,
    /* .graph_plan_free    = */ nullptr,
    /* .graph_plan_update  = */ nullptr,
    /* .graph_plan_compute = */ nullptr,
    /* .graph_compute      = */ ggml_backend_xdna_graph_compute,
    /* .event_record       = */ nullptr,
    /* .event_wait         = */ nullptr,
    /* .graph_optimize     = */ nullptr,
};

// ============================================================================
// Device Interface (ggml_backend_device_i)
// ============================================================================

const char * ggml_backend_xdna_device_get_name(ggml_backend_dev_t dev) {
    auto * ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    return ctx ? ctx->name.c_str() : "XDNA0";
}

const char * ggml_backend_xdna_device_get_description(ggml_backend_dev_t dev) {
    auto * ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    return ctx ? ctx->description.c_str() : "AMD Ryzen AI NPU (XDNA2 AIE2P)";
}

void ggml_backend_xdna_device_get_memory(ggml_backend_dev_t dev, size_t * free_mem, size_t * total_mem) {
    auto * ctx = dev ? static_cast<xdna::XdnaDeviceContext *>(dev->context) : nullptr;
    query_device_memory(ctx, free_mem, total_mem);
}

enum ggml_backend_dev_type ggml_backend_xdna_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return xdna::XdnaConfig::get().accel_mode
        ? GGML_BACKEND_DEVICE_TYPE_ACCEL
        : GGML_BACKEND_DEVICE_TYPE_IGPU;
}

void ggml_backend_xdna_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_xdna_device_get_name(dev);
    props->description = ggml_backend_xdna_device_get_description(dev);
    ggml_backend_xdna_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->type        = ggml_backend_xdna_device_get_type(dev);
    props->device_id   = nullptr;
    props->caps        = {
        /* .async                = */ false,
        /* .host_buffer          = */ false,
        /* .buffer_from_host_ptr = */ false,
        /* .events               = */ false,
        /* .mmap_support         = */ false,
#if GGML_BACKEND_API_VERSION >= 3
        /* .fast_async_host_input = */ false,
#endif
    };
}

ggml_backend_t ggml_backend_xdna_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    xdna::XdnaDeviceContext * dev_ctx = nullptr;
    bool                      counted = false;
    ggml_backend_t            hax_cpu = nullptr;
    try {
        dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
        if (!dev_ctx) {
            return nullptr;
        }

        const auto & cfg = xdna::XdnaConfig::get();
        const int32_t prev = dev_ctx->active_instances.fetch_add(1, std::memory_order_acq_rel);
        counted = true;
        if (cfg.accel_mode && prev >= 1) {
            XDNA_LOG(xdna::LogLevel::WARN,
                     "ACCEL mode active with multiple %s backend instances; do not pass --device %s when GGML_XDNA_MODE=accel",
                     dev_ctx->name.c_str(), dev_ctx->name.c_str());
        }

        ggml_backend_dev_t cpu_dev = get_hax_cpu_device();
        if (!cpu_dev) {
            XDNA_LOG(xdna::LogLevel::ERROR, "Failed to resolve CPU device via ggml_backend_dev_by_type");
            dev_ctx->active_instances.fetch_sub(1, std::memory_order_acq_rel);
            return nullptr;
        }

        hax_cpu = ggml_backend_dev_init(cpu_dev, nullptr);
        if (!hax_cpu) {
            dev_ctx->active_instances.fetch_sub(1, std::memory_order_acq_rel);
            return nullptr;
        }

        ggml_backend_reg_t cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto cpu_set_n_threads = cpu_reg
            ? reinterpret_cast<ggml_backend_set_n_threads_t>(
                  ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_n_threads"))
            : nullptr;
        auto cpu_set_abort_cb = cpu_reg
            ? reinterpret_cast<ggml_backend_set_abort_callback_t>(
                  ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_set_abort_callback"))
            : nullptr;

        const int32_t n_threads = cfg.cpu_threads > 0 ? cfg.cpu_threads : xdna::detect_physical_cores();
        if (cpu_set_n_threads) {
            cpu_set_n_threads(hax_cpu, n_threads);
        }

        auto bctx = std::make_unique<XdnaBackendContext>();
        bctx->dev_ctx           = dev_ctx;
        bctx->hax_cpu_backend   = hax_cpu;
        bctx->cpu_set_n_threads = cpu_set_n_threads;
        bctx->cpu_set_abort_cb  = cpu_set_abort_cb;
        bctx->exec_engine       = std::make_unique<xdna::XdnaExecEngine>(dev_ctx);

        xdna::xdna_stats_init();

        ggml_backend_t backend = new ggml_backend {
            /* .guid    = */ ggml_backend_xdna_guid(),
            /* .iface   = */ ggml_backend_xdna_i,
            /* .device  = */ dev,
            /* .context = */ bctx.release(),
        };
        return backend;
    } catch (const std::exception & e) {
        if (hax_cpu) {
            ggml_backend_free(hax_cpu);
        }
        if (counted && dev_ctx) {
            dev_ctx->active_instances.fetch_sub(1, std::memory_order_acq_rel);
        }
        XDNA_LOG(xdna::LogLevel::ERROR, "Failed to initialize XDNA backend: %s", e.what());
        return nullptr;
    } catch (...) {
        if (hax_cpu) {
            ggml_backend_free(hax_cpu);
        }
        if (counted && dev_ctx) {
            dev_ctx->active_instances.fetch_sub(1, std::memory_order_acq_rel);
        }
        return nullptr;
    }
}

ggml_backend_buffer_type_t ggml_backend_xdna_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    return dev_ctx ? dev_ctx->host_buft : nullptr;
}

ggml_backend_buffer_type_t ggml_backend_xdna_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return nullptr;
}

ggml_backend_buffer_type_t * ggml_backend_xdna_device_get_extra_bufts(ggml_backend_dev_t dev) {
    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    const auto & cfg = xdna::XdnaConfig::get();
    if (dev_ctx && cfg.enable_repack && !cfg.accel_mode && dev_ctx->excl_buft != nullptr) {
        return dev_ctx->extra_bufts;
    }
    return nullptr;
}

bool ggml_backend_xdna_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(dev);
    if (!buft) {
        return false;
    }
    if (xdna::xdna_is_xdna_host_buft(buft)) {
        return true;
    }
    if (xdna::xdna_is_xdna_excl_buft(buft)) {
        const auto & cfg = xdna::XdnaConfig::get();
        return cfg.enable_repack && !cfg.accel_mode;
    }
    return ggml_backend_buft_is_host(buft);
}

bool ggml_backend_xdna_device_offload_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    GGML_UNUSED(dev);
    GGML_UNUSED(op);
    return false;
}

namespace {

bool is_npu_supported_weight_dtype(ggml_type t) noexcept {
    if (t == GGML_TYPE_Q8_0 || t == GGML_TYPE_NVFP4) {
        return false;
    }
#if GGML_BACKEND_API_VERSION >= 3
    if (ggml_needs_scale(t)) {
        return false;
    }
#endif
    return xdna::xdna_dtype_supported_by_npu(t);
}

bool op_has_unsupported_extra_srcs(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return true;
    }
    if (op->op == GGML_OP_MUL_MAT) {
        for (int i = 2; i < GGML_MAX_SRC; ++i) {
            if (op->src[i] != nullptr) {
                return true;
            }
        }
    } else if (op->op == GGML_OP_MUL_MAT_ID) {
        for (int i = 3; i < GGML_MAX_SRC; ++i) {
            if (op->src[i] != nullptr) {
                return true;
            }
        }
    }
    return false;
}

bool op_requests_f32_prec(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return false;
    }
#if GGML_BACKEND_API_VERSION >= 3
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
        return ggml_prec_get_acc(op) == GGML_PREC_F32 ||
               ggml_prec_get_src(op, 1) == GGML_PREC_F32;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        return ggml_prec_get_acc(op) == GGML_PREC_F32;
    }
#else
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
        return static_cast<enum ggml_prec>(ggml_get_op_params_i32(op, 0)) == GGML_PREC_F32;
    }
    if (op->op == GGML_OP_FLASH_ATTN_EXT) {
        return ggml_flash_attn_ext_get_prec(op) == GGML_PREC_F32;
    }
#endif
    return false;
}

bool op_has_unsupported_dtype(const struct ggml_tensor * op) noexcept {
    if (!op) {
        return true;
    }
    if (op->type == GGML_TYPE_NVFP4) {
        return true;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (op->src[i] != nullptr && op->src[i]->type == GGML_TYPE_NVFP4) {
            return true;
        }
    }
    if (op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) {
        if (!op->src[0] || !op->src[1]) {
            return true;
        }
        if (op->op == GGML_OP_MUL_MAT_ID && !op->src[2]) {
            return true;
        }
        if (op->type == GGML_TYPE_Q8_0 ||
            op->src[0]->type == GGML_TYPE_Q8_0 ||
            op->src[1]->type == GGML_TYPE_Q8_0) {
            return true;
        }
#if GGML_BACKEND_API_VERSION >= 3
        if (ggml_needs_scale(op->src[0]->type) || ggml_needs_scale(op->src[1]->type)) {
            return true;
        }
#endif
    }
    return false;
}

} // namespace

bool ggml_backend_xdna_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (!dev || !op) {
        return false;
    }
    auto * dev_ctx = static_cast<xdna::XdnaDeviceContext *>(dev->context);
    if (!dev_ctx) {
        return false;
    }

    const auto & cfg = xdna::XdnaConfig::get();
    if (cfg.disabled) {
        return false;
    }

    // R-6: Always reject Hadamard-hinted MUL_MAT
    if (op->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }

    // Never claim ops with unimplemented scale/input_scale/extra srcs, explicit F32 precision,
    // or unsupported dtypes (Q8_0, NVFP4, scaled types) in either ACCEL or IGPU mode.
    if (op_has_unsupported_extra_srcs(op) ||
        op_requests_f32_prec(op) ||
        op_has_unsupported_dtype(op)) {
        return false;
    }

    // R-9 health latch check
    if (dev_ctx->unhealthy.load(std::memory_order_acquire)) {
        if (cfg.accel_mode) {
            return false;
        }
        if (op_has_foreign_weight_buffer(op)) {
            return false;
        }
        // In IGPU mode, if tensors are already pre-allocated in XDNA_Host, HAX must still
        // support them via CPU device so llama-server never hits GGML_ABORT at ggml-backend.cpp:930.
        if (op_has_preallocated_xdna_tensor(op)) {
            return hax_supports_op(op);
        }
        return false;
    }

    const int64_t T = cfg.npu_decode ? 1 : static_cast<int64_t>(cfg.min_batch);
    const int64_t M = compute_effective_batch(op);

    // Mode 2a: ACCEL mode (NPU prefill GEMM/MoE/FA only; never claim norms/embd/views/decode)
    if (cfg.accel_mode) {
        if (op->op == GGML_OP_FLASH_ATTN_EXT) {
            if (!cfg.enable_fa || !op->src[0] || !op->src[1] || !op->src[2]) {
                return false;
            }
            if (M < T) {
                return false;
            }
            if (!all_nonnull_buffers_are_host(op) || !hax_supports_op(op)) {
                return false;
            }
            xdna::XdnaExecEngine probe(dev_ctx);
            return probe.supports_flash_attn_shape(op);
        }

        if (op->op != GGML_OP_MUL_MAT && op->op != GGML_OP_MUL_MAT_ID) {
            return false;
        }
        if (op->op == GGML_OP_MUL_MAT_ID && !cfg.claim_mul_mat_id) {
            return false;
        }
        if (!op->src[0] || !op->src[1]) {
            return false;
        }
        if (op->op == GGML_OP_MUL_MAT_ID && !op->src[2]) {
            return false;
        }
        if (compute_accel_batch(op) < T) {
            return false;
        }
        if (op->type != GGML_TYPE_F32 || op->src[1]->type != GGML_TYPE_F32) {
            return false;
        }
        if (!is_npu_supported_weight_dtype(op->src[0]->type)) {
            return false;
        }
        if (!ggml_is_contiguous(op->src[0]) || ggml_is_transposed(op->src[0])) {
            return false;
        }
        if (!tensor_nonnull_buffers_are_native_host(op->src[0])) {
            return false;
        }
        // Unbundled shapes (no T1 .xclbin for this (dtype, N, K), e.g. the Qwen3.5/3.8 SSM
        // ssm_alpha/ssm_beta projections with N=32/48) are claimed on purpose. The T1 lookup
        // is not consulted here: try_execute_t1() misses its cached index in O(1) and the op
        // runs on the in-process HAX CPU backend straight from the XDNA_Host weights
        // (OK_CPU_FALLBACK, never an R-9 fault). The same reasoning applies to N-gated small-N
        // MUL_MATs (GGML_XDNA_MIN_N): supports_op still claims them, and the graph_compute
        // route check leaves them on HAX instead of the NPU.
        //
        // Rejecting either case would NOT route it to plain CPU:
        // ggml_backend_sched_backend_from_buffer() would pick CPU (last backend) for the
        // host-resident weight, then the op_offload pass (llama-bench default: on) asks every
        // higher-priority backend; Vulkan's supports_op does not inspect src buffers and its
        // offload_op fires for batch >= 32, so the op would move to Vulkan0 and the weight
        // would be copied into Vulkan compute buffers (GTT growth + a per-eval memcpy).
        // See docs/v2_parallel_cohercer_plan.md, "Unbundled-shape routing".
        return hax_supports_op(op);
    }

    // Mode 1 / Mode 3: IGPU mode with HAX
    // R-6 CRITICAL FIX: Negative foreign-weight exclusion BEFORE delegating to HAX or NPU.
    // Prevents XDNA0 from hijacking CPU/Vulkan_Host layers under partial -ngl while
    // preserving NULL-buffer intermediate activations during Pass 2 expansion and
    // 0-byte USAGE_ANY dummy probes during weight_buft_supported.
    if (op_has_foreign_weight_buffer(op)) {
        return false;
    }

    if (op->op == GGML_OP_MUL_MAT && cfg.enable_repack && op->src[0] != nullptr) {
        const ggml_type wt = op->src[0]->type;
        if ((wt == GGML_TYPE_Q6_K || wt == GGML_TYPE_Q4_0 || wt == GGML_TYPE_Q8_0) &&
            op->src[0]->buffer != nullptr && op->src[0]->buffer->buft != nullptr &&
            xdna::xdna_is_xdna_host_buft(op->src[0]->buffer->buft)) {
            // Force fallback to XDNA_Excl per R-2 when opt-in repack is enabled
            return false;
        }
    }

    if ((op->op == GGML_OP_MUL_MAT || op->op == GGML_OP_MUL_MAT_ID) &&
        op->src[0] != nullptr &&
        op->src[1] != nullptr &&
        M >= T &&
        op->type == GGML_TYPE_F32 &&
        op->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(op->src[0]) &&
        !ggml_is_transposed(op->src[0]) &&
        is_npu_supported_weight_dtype(op->src[0]->type)) {
        if (op->op == GGML_OP_MUL_MAT_ID && !op->src[2]) {
            return false;
        }
        if (op->src[0]->buffer != nullptr && xdna::xdna_is_xdna_excl_buft(op->src[0]->buffer->buft)) {
            return true;
        }
        if (all_nonnull_buffers_are_host(op) && hax_supports_op(op)) {
            return true;
        }
    }

    // HAX path (R-6): delegate any host-backed op (M < T, norms, RoPE, KV SET_ROWS, views, etc.) to CPU
    return hax_supports_op(op);
}

const struct ggml_backend_device_i ggml_backend_xdna_device_i = {
    /* .get_name             = */ ggml_backend_xdna_device_get_name,
    /* .get_description      = */ ggml_backend_xdna_device_get_description,
    /* .get_memory           = */ ggml_backend_xdna_device_get_memory,
    /* .get_type             = */ ggml_backend_xdna_device_get_type,
    /* .get_props            = */ ggml_backend_xdna_device_get_props,
    /* .init_backend         = */ ggml_backend_xdna_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_xdna_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_xdna_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_xdna_device_supports_op,
    /* .supports_buft        = */ ggml_backend_xdna_device_supports_buft,
    /* .offload_op           = */ ggml_backend_xdna_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

// ============================================================================
// Registry Interface (ggml_backend_reg_i) & Enumeration
// ============================================================================

void ensure_devices_enumerated(ggml_backend_reg_t reg) {
    auto & state = get_registry_state();
    std::lock_guard<std::mutex> lk(state.mu);
    if (state.initialized) {
        return;
    }
    state.initialized = true;

    const auto & cfg = xdna::XdnaConfig::get();
    if (cfg.disabled) {
        return;
    }

    for (int32_t idx = 0; idx < GGML_XDNA_MAX_DEVICES; ++idx) {
        const std::string node = "/dev/accel/accel" + std::to_string(idx);
        if (::access(node.c_str(), R_OK | W_OK) != 0) {
            continue;
        }

        auto ctx = std::make_unique<xdna::XdnaDeviceContext>();
        ctx->dev_index       = idx;
        ctx->accel_node      = node;
        ctx->name            = "XDNA" + std::to_string(idx);
        ctx->description     = "AMD Ryzen AI NPU (XDNA2 AIE2P)";
        ctx->total_mem_bytes = cfg.max_mem_bytes;

        query_amdxdna_device_metadata(node, *ctx);

#if defined(GGML_XDNA_HAS_XRT)
        try {
            ctx->xrt_dev       = std::make_shared<xrt::device>(static_cast<unsigned int>(idx));
            ctx->xrt_available = true;
        } catch (const std::exception & e) {
            XDNA_LOG(xdna::LogLevel::WARN,
                     "Failed to open XRT device %d (%s): %s; CPU fallback mode active",
                     idx, node.c_str(), e.what());
            ctx->xrt_available = false;
        } catch (...) {
            ctx->xrt_available = false;
        }
#endif

        auto dev = std::make_unique<ggml_backend_device>(ggml_backend_device {
            /* .iface   = */ ggml_backend_xdna_device_i,
            /* .reg     = */ reg,
            /* .context = */ ctx.get(),
        });

        ctx->host_buft = xdna::xdna_create_host_buft(ctx.get(), dev.get());
        if (cfg.enable_repack) {
            ctx->excl_buft      = xdna::xdna_create_excl_buft(ctx.get(), dev.get());
            ctx->extra_bufts[0] = ctx->excl_buft;
            ctx->extra_bufts[1] = nullptr;
        }

        XDNA_LOG(xdna::LogLevel::INFO,
                 "Enumerated %s (%s) cols=%u rows=%u aie=%uMHz xrt=%s mode=%s",
                 ctx->name.c_str(), ctx->accel_node.c_str(),
                 ctx->num_cols, ctx->num_rows, ctx->aie_mhz,
                 ctx->xrt_available ? "yes" : "no",
                 cfg.accel_mode ? "accel" : "igpu");
        XDNA_LOG(xdna::LogLevel::INFO,
                 "MUL_MAT_ID ACCEL claim: %d (GGML_XDNA_CLAIM_MUL_MAT_ID, allow_t2=%d)",
                 cfg.claim_mul_mat_id ? 1 : 0, cfg.t1.allow_t2 ? 1 : 0);

        state.dev_ctxs.push_back(std::move(ctx));
        state.devices.push_back(std::move(dev));
    }
}

xdna::XdnaDeviceContext * get_dev_ctx(int32_t dev_num) {
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    ensure_devices_enumerated(reg);
    auto & state = get_registry_state();
    std::lock_guard<std::mutex> lk(state.mu);
    if (dev_num < 0 || static_cast<size_t>(dev_num) >= state.dev_ctxs.size()) {
        return nullptr;
    }
    return state.dev_ctxs[static_cast<size_t>(dev_num)].get();
}

const char * ggml_backend_xdna_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_XDNA_NAME;
}

size_t ggml_backend_xdna_reg_get_device_count(ggml_backend_reg_t reg) {
    if (xdna::XdnaConfig::get().disabled) {
        return 0;
    }
    ensure_devices_enumerated(reg);
    auto & state = get_registry_state();
    std::lock_guard<std::mutex> lk(state.mu);
    return state.devices.size();
}

ggml_backend_dev_t ggml_backend_xdna_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ensure_devices_enumerated(reg);
    auto & state = get_registry_state();
    std::lock_guard<std::mutex> lk(state.mu);
    if (index >= state.devices.size()) {
        return nullptr;
    }
    return state.devices[index].get();
}

void * ggml_backend_xdna_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (!name) {
        return nullptr;
    }
    if (std::strcmp(name, "ggml_backend_set_n_threads") == 0) {
        ggml_backend_set_n_threads_t fn = ggml_backend_xdna_set_n_threads;
        return reinterpret_cast<void *>(fn);
    }
    if (std::strcmp(name, "ggml_backend_set_abort_callback") == 0) {
        ggml_backend_set_abort_callback_t fn = ggml_backend_xdna_set_abort_callback;
        return reinterpret_cast<void *>(fn);
    }
    if (std::strcmp(name, "ggml_backend_dev_get_extra_bufts") == 0) {
        ggml_backend_dev_get_extra_bufts_t fn = ggml_backend_xdna_device_get_extra_bufts;
        return reinterpret_cast<void *>(fn);
    }
    if (std::strcmp(name, "ggml_backend_xdna_is_healthy") == 0) {
        return reinterpret_cast<void *>(ggml_backend_xdna_is_healthy);
    }
    if (std::strcmp(name, "ggml_backend_xdna_get_fault_count") == 0) {
        return reinterpret_cast<void *>(ggml_backend_xdna_get_fault_count);
    }
    if (std::strcmp(name, "ggml_backend_xdna_reset_health") == 0) {
        return reinterpret_cast<void *>(ggml_backend_xdna_reset_health);
    }
    return nullptr;
}

const struct ggml_backend_reg_i ggml_backend_xdna_reg_i = {
    /* .get_name         = */ ggml_backend_xdna_reg_get_name,
    /* .get_device_count = */ ggml_backend_xdna_reg_get_device_count,
    /* .get_device       = */ ggml_backend_xdna_reg_get_device,
    /* .get_proc_address = */ ggml_backend_xdna_get_proc_address,
};

int ggml_backend_xdna_score(void) {
    if (xdna::XdnaConfig::get().disabled) {
        return 0;
    }
    if (ggml_backend_xdna_get_device_count() == 0) {
        return 0;
    }
    return 65;
}

} // namespace

// V3-R2: N-aware ACCEL routing gate. The "N" of the per-shape stats keys (q4k_n256_k1536) is
// the weight row count, i.e. src0->ne[1] / the output width; K is src0->ne[0]. Refuse NPU
// admission for a dense MUL_MAT when that N is below the configured threshold. A per-quant
// override (GGML_XDNA_MIN_N_<TYPE>) wins over the global GGML_XDNA_MIN_N. Defaults to 0
// (disabled) so the historical M >= min_batch decision is unchanged.
//
// This lives in namespace xdna (not the file-local anonymous namespace) only so the test
// suite can call it; XDNA_INTERNAL_API keeps it out of the .so's exported symbol list.
namespace xdna {

XDNA_INTERNAL_API bool mul_mat_n_below_gate(const XdnaConfig & cfg, const struct ggml_tensor * op) noexcept {
    if (!op || op->op != GGML_OP_MUL_MAT || !op->src[0]) {
        return false;
    }
    const int32_t min_n = cfg.min_n_for(op->src[0]->type);
    return min_n > 0 && op->src[0]->ne[1] < static_cast<int64_t>(min_n);
}

// Max-M gate: true when the MUL_MAT's token rows `m` exceed the limit configured for its weight
// dtype (GGML_XDNA_T1_MAX_M_<TYPE> wins over GGML_XDNA_T1_MAX_M; 0 = no limit).
XDNA_INTERNAL_API bool mul_mat_m_above_gate(const XdnaConfig & cfg, const struct ggml_tensor * op,
                                            int64_t m) noexcept {
    if (!op || op->op != GGML_OP_MUL_MAT || !op->src[0]) {
        return false;
    }
    const int32_t max_m = cfg.max_m_for(op->src[0]->type);
    return max_m > 0 && m > static_cast<int64_t>(max_m);
}

} // namespace xdna

// ============================================================================
// Public C API (include/ggml-xdna.h) & Dynamic Plugin Entrypoints
// ============================================================================

extern "C" {

ggml_backend_reg_t ggml_backend_xdna_reg(void) {
    static struct ggml_backend_reg reg = {
        /* .api_version = */ GGML_BACKEND_API_VERSION,
        /* .iface       = */ ggml_backend_xdna_reg_i,
        /* .context     = */ nullptr,
    };
    return &reg;
}

ggml_backend_t ggml_backend_xdna_init(int32_t dev_num) {
    if (dev_num < 0 || xdna::XdnaConfig::get().disabled) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    ggml_backend_dev_t dev = ggml_backend_xdna_reg_get_device(reg, static_cast<size_t>(dev_num));
    if (!dev) {
        return nullptr;
    }
    return ggml_backend_xdna_device_init_backend(dev, nullptr);
}

bool ggml_backend_is_xdna(ggml_backend_t backend) {
    return backend != nullptr && ggml_guid_matches(backend->guid, ggml_backend_xdna_guid());
}

int32_t ggml_backend_xdna_get_device_count(void) {
    return static_cast<int32_t>(ggml_backend_xdna_reg_get_device_count(ggml_backend_xdna_reg()));
}

void ggml_backend_xdna_get_device_description(int32_t device, char * description, size_t description_size) {
    if (!description || description_size == 0) {
        return;
    }
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(device);
    const char * desc = ctx ? ctx->description.c_str() : "";
    std::snprintf(description, description_size, "%s", desc);
}

void ggml_backend_xdna_get_device_memory(int32_t device, size_t * free_mem, size_t * total_mem) {
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(device);
    if (!ctx) {
        if (free_mem) {
            *free_mem = 0;
        }
        if (total_mem) {
            *total_mem = 0;
        }
        return;
    }
    query_device_memory(ctx, free_mem, total_mem);
}

ggml_backend_buffer_type_t ggml_backend_xdna_host_buffer_type(int32_t dev_num) {
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(dev_num);
    return ctx ? ctx->host_buft : nullptr;
}

bool ggml_backend_xdna_is_healthy(int32_t dev_num) {
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(dev_num);
    if (!ctx) {
        return false;
    }
    return !ctx->unhealthy.load(std::memory_order_acquire);
}

uint32_t ggml_backend_xdna_get_fault_count(int32_t dev_num) {
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(dev_num);
    if (!ctx) {
        return 0;
    }
    return ctx->total_faults.load(std::memory_order_acquire);
}

void ggml_backend_xdna_reset_health(int32_t dev_num) {
    xdna::XdnaDeviceContext * ctx = get_dev_ctx(dev_num);
    if (ctx) {
        ctx->reset_health();
    }
}

} // extern "C"

GGML_BACKEND_DL_IMPL(ggml_backend_xdna_reg)
GGML_BACKEND_DL_SCORE_IMPL(ggml_backend_xdna_score)
