// ggml-xdna — CTest suite: test_staging_stats
//
// WP-M2 / D7(a): staging BO byte accounting is reported in the stats JSON only
// when v2 co-execution is on or GGML_XDNA_STATS_STAGING=1. The default v1.0.3
// document must stay byte-identical (no "staging_" keys), so Invariant I6 is not
// amended.
//
// This test needs no XRT device and no model:
//   (a) default env: no "staging_" keys and the JSON equals a captured v1.0.3 sample;
//   (b) GGML_XDNA_STATS_STAGING=1, v2 off: both keys present and 0;
//   (c) v2 co-execution mode on: both keys present, even with the env flag unset;
//   (d) accounting unit check: now rises/falls and peak is monotonic, no underflow;
//   (e) VmPeak <= 250 MiB.
//
// The accounting helpers are defined in src/xdna-exec.cpp with hidden visibility,
// so they are reachable here through ggml-xdna-objs while libggml-xdna.so gains
// no exported symbol.

#include "ggml-xdna.h"
#include "xdna_common.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

#include <unistd.h>

// Internal WP-M2 helpers (hidden; not part of the plugin ABI).
namespace xdna {
void xdna_staging_add(uint64_t bytes) noexcept;
void xdna_staging_sub(uint64_t bytes) noexcept;
void xdna_staging_replace(uint64_t old_bytes, uint64_t new_bytes) noexcept;
void xdna_staging_snapshot(uint64_t & now, uint64_t & peak) noexcept;
} // namespace xdna

namespace {

int g_checks   = 0;
int g_failures = 0;

void check(bool cond, const char * msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
    }
}

bool read_vm_status(size_t & vm_peak_kb, size_t & vm_hwm_kb) {
    vm_peak_kb = 0;
    vm_hwm_kb  = 0;
    std::FILE * f = std::fopen("/proc/self/status", "r");
    if (!f) {
        return false;
    }
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "VmPeak:", 7) == 0) {
            vm_peak_kb = static_cast<size_t>(std::strtoull(line + 7, nullptr, 10));
        } else if (std::strncmp(line, "VmHWM:", 6) == 0) {
            vm_hwm_kb = static_cast<size_t>(std::strtoull(line + 6, nullptr, 10));
        }
    }
    std::fclose(f);
    return vm_peak_kb > 0;
}

// Sets (or unsets, when value is nullptr) one env var for its scope and reloads
// XdnaConfig, restoring the previous value on exit.
class EnvScope {
public:
    EnvScope(const char * name, const char * value) : name_(name) {
        if (const char * old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        set(value);
    }
    ~EnvScope() {
        if (had_) {
            setenv(name_, old_.c_str(), 1);
        } else {
            unsetenv(name_);
        }
        xdna::XdnaConfig::reload_from_env();
    }
    EnvScope(const EnvScope &) = delete;
    EnvScope & operator=(const EnvScope &) = delete;

private:
    void set(const char * value) {
        if (value != nullptr) {
            setenv(name_, value, 1);
        } else {
            unsetenv(name_);
        }
        xdna::XdnaConfig::reload_from_env();
    }

    const char * name_;
    bool         had_ = false;
    std::string  old_;
};

std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

// Reads an unsigned JSON integer for `key`, skipping whitespace after the colon.
bool json_u64_in(const std::string & text, size_t search_from, const char * key, uint64_t & value) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t pos = text.find(pat, search_from);
    if (pos == std::string::npos) {
        return false;
    }
    size_t i = pos + pat.size();
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
        ++i;
    }
    if (i >= text.size() || text[i] != ':') {
        return false;
    }
    ++i;
    while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\n' || text[i] == '\r')) {
        ++i;
    }
    if (i >= text.size() || text[i] < '0' || text[i] > '9') {
        return false;
    }
    uint64_t v = 0;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        v = v * 10 + static_cast<uint64_t>(text[i] - '0');
        ++i;
    }
    value = v;
    return true;
}

// Captured v1.0.3 document for a fresh process: auto profile, no ACCEL, no counters,
// empty per_shape. The !v2_on branch in xdna_stats_dump() must reproduce this
// byte for byte when the staging flag is off (I6).
const char * kCapturedV103Sample =
    "{\n"
    "  \"schema\": \"ggml-xdna-stats-v1\",\n"
    "  \"profile\": \"auto\",\n"
    "  \"fast_math\": false,\n"
    "  \"accel_mode\": false,\n"
    "  \"npu_t1_dispatches\": 0,\n"
    "  \"npu_t1_slices\": 0,\n"
    "  \"npu_t1_flops\": 0,\n"
    "  \"npu_t1_us\": 0,\n"
    "  \"npu_t1_kernel_us\": 0,\n"
    "  \"cpu_fallbacks_no_bundle\": 0,\n"
    "  \"cpu_fallbacks_other\": 0,\n"
    "  \"hw_faults\": 0,\n"
    "  \"per_shape\": {}\n"
    "}\n";

// Snapshots the current config into the telemetry state (the dump reads its own
// snapshot), advances the generation so a dump is not skipped, and writes the JSON.
bool write_stats(const std::string & path, const char * v2_mode) {
    xdna::xdna_stats_init();
    xdna::xdna_stats_set_v2_mode(v2_mode);
    xdna::xdna_stats_dump();
    return !read_file_text(path).empty();
}

void test_default_env_is_v103() {
    std::fprintf(stderr, "[test] default env reproduces v1.0.3 (no staging keys)\n");

    EnvScope prof("GGML_XDNA_PROFILE", nullptr);
    EnvScope fast("GGML_XDNA_FAST_MATH", nullptr);
    EnvScope mode("GGML_XDNA_MODE", nullptr);
    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);
    EnvScope staging("GGML_XDNA_STATS_STAGING", nullptr);
    EnvScope v2("GGML_XDNA_V2_COEXEC", nullptr);

    const std::string path = std::string("test_staging_stats_default_") + std::to_string(::getpid()) + ".json";
    EnvScope stats_out("GGML_XDNA_STATS_OUT", path.c_str());

    check(write_stats(path, "off"), "stats JSON written with default env");

    const std::string json = read_file_text(path);
    std::remove(path.c_str());

    check(json == kCapturedV103Sample, "default stats JSON is byte-identical to the v1.0.3 sample");
    check(json.find("staging_") == std::string::npos, "default stats JSON has no staging_ keys");
    if (json != kCapturedV103Sample) {
        std::fprintf(stderr, "--- expected (%zu bytes) ---\n%s--- actual (%zu bytes) ---\n%s---\n",
                     std::strlen(kCapturedV103Sample), kCapturedV103Sample, json.size(), json.c_str());
    }
}

void test_staging_env_reports_zero() {
    std::fprintf(stderr, "[test] GGML_XDNA_STATS_STAGING=1 reports zero bytes\n");

    EnvScope prof("GGML_XDNA_PROFILE", nullptr);
    EnvScope fast("GGML_XDNA_FAST_MATH", nullptr);
    EnvScope mode("GGML_XDNA_MODE", nullptr);
    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);
    EnvScope v2("GGML_XDNA_V2_COEXEC", nullptr);
    EnvScope staging("GGML_XDNA_STATS_STAGING", "1");

    const std::string path = std::string("test_staging_stats_env_") + std::to_string(::getpid()) + ".json";
    EnvScope stats_out("GGML_XDNA_STATS_OUT", path.c_str());

    check(write_stats(path, "off"), "stats JSON written with GGML_XDNA_STATS_STAGING=1");

    const std::string json = read_file_text(path);
    std::remove(path.c_str());

    uint64_t now = 1, peak = 1;
    check(json_u64_in(json, 0, "staging_bytes_now", now), "staging_bytes_now present");
    check(json_u64_in(json, 0, "staging_bytes_peak", peak), "staging_bytes_peak present");
    check(now == 0, "staging_bytes_now is 0 when no BOs are allocated");
    check(peak == 0, "staging_bytes_peak is 0 when no BOs are allocated");
    check(json.find("\"v2_coexec\"") == std::string::npos, "v2_coexec block stays absent with v2 off");
}

void test_v2_mode_reports_staging() {
    std::fprintf(stderr, "[test] v2 co-execution mode reports staging bytes without the env flag\n");

    EnvScope prof("GGML_XDNA_PROFILE", nullptr);
    EnvScope fast("GGML_XDNA_FAST_MATH", nullptr);
    EnvScope mode("GGML_XDNA_MODE", nullptr);
    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);
    EnvScope staging("GGML_XDNA_STATS_STAGING", nullptr);
    EnvScope v2("GGML_XDNA_V2_COEXEC", "cpu");

    const std::string path = std::string("test_staging_stats_v2_") + std::to_string(::getpid()) + ".json";
    EnvScope stats_out("GGML_XDNA_STATS_OUT", path.c_str());

    check(write_stats(path, "cpu"), "stats JSON written with v2 mode on");

    const std::string json = read_file_text(path);
    std::remove(path.c_str());

    uint64_t now = 1, peak = 1;
    check(json.find("\"v2_coexec\"") != std::string::npos, "v2_coexec block present");
    check(json_u64_in(json, 0, "staging_bytes_now", now), "staging_bytes_now present in v2 document");
    check(json_u64_in(json, 0, "staging_bytes_peak", peak), "staging_bytes_peak present in v2 document");
    check(now == 0, "staging_bytes_now is 0 when no BOs are allocated (v2 path)");
    check(peak == 0, "staging_bytes_peak is 0 when no BOs are allocated (v2 path)");
}

void test_accounting_unit() {
    std::fprintf(stderr, "[test] accounting rises, falls and clamps at zero\n");

    uint64_t now = 0, peak = 0;
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 0, "staging_now starts at 0");

    xdna::xdna_staging_add(4096);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 4096, "add(4096) raises now");
    check(peak >= 4096, "add(4096) raises peak");

    xdna::xdna_staging_add(8192);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 12288, "second add accumulates now");
    check(peak >= 12288, "peak follows now");

    xdna::xdna_staging_sub(12288);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 0, "sub releases all bytes");
    check(peak >= 12288, "peak is monotonic across release");

    xdna::xdna_staging_sub(4096);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 0, "over-release clamps at 0 (no underflow)");

    xdna::xdna_staging_replace(0, 16384);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 16384, "replace(0 -> 16384) allocates");
    check(peak >= 16384, "replace raises peak");

    xdna::xdna_staging_replace(16384, 4096);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 4096, "replace shrinks now to the new capacity");
    check(peak >= 16384, "peak keeps the high-water mark");

    xdna::xdna_staging_sub(4096);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 0, "final release returns now to 0");

    // Same-capacity replacement models the transient overlap: the new BO is
    // allocated before the old one is released, so the high-water mark must see
    // both. This mirrors XdnaAStageSlot::ensure / XdnaStageRing::ensure when the
    // memory group changes but the requested size does not.
    xdna::xdna_staging_replace(0, 16384);
    xdna::xdna_staging_replace(16384, 16384);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 16384, "same-capacity replace keeps now at one BO");
    check(peak >= 32768, "same-capacity replace captures the 2x overlap in peak");

    // Map-failure rollback: the allocator adds before .map(); if .map() throws the
    // catch block subtracts the same amount, restoring now exactly.
    const uint64_t before_rollback = now;
    xdna::xdna_staging_add(8192);
    xdna::xdna_staging_sub(8192);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == before_rollback, "add/sub rollback restores now cleanly");

    xdna::xdna_staging_sub(16384);
    xdna::xdna_staging_snapshot(now, peak);
    check(now == 0, "same-capacity release returns now to 0");
}

void test_vm_ceiling() {
    size_t vm_peak_kb = 0, vm_hwm_kb = 0;
    check(read_vm_status(vm_peak_kb, vm_hwm_kb), "/proc/self/status readable");
    std::fprintf(stderr, "  [mem] VmPeak=%.1f MiB, VmHWM=%.1f MiB\n",
                 static_cast<double>(vm_peak_kb) / 1024.0,
                 static_cast<double>(vm_hwm_kb) / 1024.0);
    check(vm_peak_kb <= 250u * 1024u, "VmPeak <= 250 MiB");
}

} // namespace

int main() {
    test_default_env_is_v103();
    test_staging_env_reports_zero();
    test_v2_mode_reports_staging();
    // Run the accounting unit check last: its high-water mark is monotonic and
    // process-global, so the zero-byte JSON checks must run before it.
    test_accounting_unit();
    test_vm_ceiling();

    std::fprintf(stderr, "test_staging_stats: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
