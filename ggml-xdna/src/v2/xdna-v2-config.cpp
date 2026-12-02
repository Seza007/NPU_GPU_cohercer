// ggml-xdna v2 configuration (WP-06): environment parsing and weak factory defaults.
#include "xdna-coexec.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace xdna::v2 {

namespace {

constexpr int64_t kCpuThreadsMin     = 1;
constexpr int64_t kCpuThreadsMax     = 64;
constexpr int64_t kCpuThreadsDefault = 4;

constexpr int64_t kReplicaMbMin     = 0;
constexpr int64_t kReplicaMbMax     = 16384;
constexpr int64_t kReplicaMbDefault = 0;

constexpr const char * kSplitTableEnv   = "GGML_XDNA_V2_SPLIT_TABLE";
constexpr const char * kCoexecEnv       = "GGML_XDNA_V2_COEXEC";
constexpr const char * kCpuThreadsEnv   = "GGML_XDNA_V2_CPU_THREADS";
constexpr const char * kReplicaMbEnv    = "GGML_XDNA_V2_REPLICA_MB";
constexpr const char * kReplicaMatchEnv = "GGML_XDNA_V2_REPLICA_MATCH";
constexpr const char * kDefaultMatch    = "ffn_up";

std::string to_lower(const char * val) {
    std::string s(val != nullptr ? val : "");
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

// Returns default_val when *val* is unset, empty or not a number at all; clamps a parsed
// number into [min_val, max_val] (the existing XdnaConfig parsers clamp the same way).
int64_t parse_env_range(const char * val, int64_t default_val, int64_t min_val, int64_t max_val) noexcept {
    if (val == nullptr || val[0] == '\0') {
        return default_val;
    }
    const char * p = val;
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p)) != 0) {
        ++p;
    }
    errno = 0;
    char * end = nullptr;
    const long long parsed = std::strtoll(p, &end, 10);
    if (end == p || errno == ERANGE) {
        return default_val;
    }
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end)) != 0) {
        ++end;
    }
    if (*end != '\0') {
        return default_val;
    }
    if (parsed < min_val) {
        return min_val;
    }
    if (parsed > max_val) {
        return max_val;
    }
    return static_cast<int64_t>(parsed);
}

} // namespace

CoexecConfig coexec_config_from_env() {
    CoexecConfig cfg;

    const char * mode_env = std::getenv(kCoexecEnv);
    if (mode_env != nullptr && mode_env[0] != '\0') {
        const std::string mode = to_lower(mode_env);
        if (mode == "off") {
            cfg.mode = CoexecConfig::Mode::OFF;
        } else if (mode == "cpu") {
            cfg.mode = CoexecConfig::Mode::CPU;
        } else if (mode == "vulkan") {
            cfg.mode = CoexecConfig::Mode::VULKAN;
        } else {
            cfg.mode = CoexecConfig::Mode::OFF;
            std::fprintf(stderr,
                         "[ggml-xdna] invalid GGML_XDNA_V2_COEXEC '%s'; using off "
                         "(expected off|cpu|vulkan)\n",
                         mode_env);
        }
    }

    if (const char * path = std::getenv(kSplitTableEnv); path != nullptr && path[0] != '\0') {
        cfg.split_table_path = path;
    }

    cfg.cpu_threads = static_cast<int>(
        parse_env_range(std::getenv(kCpuThreadsEnv), kCpuThreadsDefault, kCpuThreadsMin,
                        kCpuThreadsMax));

    const int64_t replica_mb =
        parse_env_range(std::getenv(kReplicaMbEnv), kReplicaMbDefault, kReplicaMbMin, kReplicaMbMax);
    cfg.replica_bytes = static_cast<size_t>(replica_mb) * 1024ULL * 1024ULL;

    if (const char * match = std::getenv(kReplicaMatchEnv); match != nullptr && match[0] != '\0') {
        cfg.replica_match = match;
    } else {
        cfg.replica_match = kDefaultMatch;
    }

    return cfg;
}

} // namespace xdna::v2

// Weak defaults (WP-06). The strong definitions come from WP-05 (CPU co-engine) and WP-11
// (Vulkan co-engine). Until then every test binary and the .so still link.
#if defined(__GNUC__)
#    define GGML_XDNA_V2_WEAK __attribute__((weak))
#else
#    error "ggml-xdna v2 co-engine factory defaults require a GNU-compatible compiler"
#endif

namespace xdna::v2 {

GGML_XDNA_V2_WEAK std::unique_ptr<CoEngine> make_cpu_coengine(int /*n_threads*/) {
    return nullptr;
}

GGML_XDNA_V2_WEAK std::unique_ptr<CoEngine> make_vk_coengine(const CoexecConfig & /*cfg*/) {
    return nullptr;
}

} // namespace xdna::v2
