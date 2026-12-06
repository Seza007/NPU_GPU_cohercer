// ggml-xdna — CTest suite: test_t1_lru
//
// V3-D4 / V3-D5(scan part). Needs no NPU and no model.
//   (a) LRU policy (xdna_t1_lru_acquire): at the cap only the LRU victim goes; a failed open
//       (device out of hw_context slots) evicts one more victim; evict-all is the last resort
//       and a hopeless open costs at most three attempts;
//   (b) a cyclic access pattern one larger than the cap never flushes everything;
//   (c) the shape gate scans the filesystem once per key, not once per evaluation;
//   (d) the new counters are in the stats JSON only behind the staging gate.

#include "ggml-xdna.h"
#include "xdna-cache.hpp"
#include "xdna_common.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <unistd.h>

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

// Fake T1 engine state: tracks which paths hold a "context" and how many slots the fake
// device offers (0 = unlimited).
struct Fake {
    std::vector<std::string> lru;
    std::vector<std::string> live;       // contexts the fake device currently holds
    std::vector<std::string> evicted;    // victims in eviction order
    int                      evict_all_calls = 0;
    int                      open_calls      = 0;
    size_t                   device_slots    = 0;
    int                      fail_next_opens = 0; // force this many opens to throw

    void acquire(const std::string & path, size_t cap) {
        xdna::xdna_t1_lru_acquire(
            lru, path, cap,
            [&]() {
                ++open_calls;
                if (fail_next_opens > 0) {
                    --fail_next_opens;
                    throw std::runtime_error("no hw_context slot");
                }
                if (device_slots != 0 && live.size() >= device_slots) {
                    throw std::runtime_error("no hw_context slot");
                }
                if (std::find(live.begin(), live.end(), path) == live.end()) {
                    live.push_back(path);
                }
            },
            [&](const std::string & victim) {
                evicted.push_back(victim);
                live.erase(std::remove(live.begin(), live.end(), victim), live.end());
            },
            [&]() {
                ++evict_all_calls;
                live.clear();
            });
    }
};

std::string name(int i) {
    return "ctx" + std::to_string(i);
}

uint64_t ev_count() {
    return xdna::xdna_counters().t1_ctx_evictions.load();
}

void test_cap_evicts_only_lru() {
    std::fprintf(stderr, "[test] at the cap only the LRU context is evicted\n");
    constexpr size_t CAP = 14;
    Fake f;
    for (int i = 0; i < static_cast<int>(CAP); ++i) {
        f.acquire(name(i), CAP);
    }
    check(f.lru.size() == CAP, "cap contexts resident");
    check(f.evicted.empty(), "nothing evicted below the cap");

    // Touch ctx0: it becomes most recently used, so ctx1 is the LRU victim.
    f.acquire(name(0), CAP);
    check(f.lru.back() == name(0), "re-acquired context is MRU");
    check(f.lru.size() == CAP, "re-acquire does not grow the LRU");
    check(f.evicted.empty(), "re-acquire evicts nothing");

    const uint64_t before = ev_count();
    f.acquire(name(100), CAP);
    check(f.evicted.size() == 1 && f.evicted[0] == name(1), "one new shape evicts exactly the LRU victim");
    check(f.live.size() == CAP, "all other contexts stay resident");
    check(std::find(f.live.begin(), f.live.end(), name(0)) != f.live.end(), "the touched context survived");
    check(f.evict_all_calls == 0, "evict-all not used at the cap");
    check(ev_count() - before == 1, "t1_ctx_evictions counted once");
    check(f.lru.back() == name(100) && f.lru.size() == CAP, "new context is MRU, size stays at the cap");
}

void test_cyclic_pattern_never_flushes() {
    std::fprintf(stderr, "[test] a cycle of cap+1 shapes evicts one context per access, never all\n");
    constexpr size_t CAP = 14;
    Fake f;
    const int shapes = static_cast<int>(CAP) + 1;
    for (int round = 0; round < 4; ++round) {
        for (int i = 0; i < shapes; ++i) {
            f.acquire(name(i), CAP);
        }
    }
    check(f.evict_all_calls == 0, "no evict-all across the cycle");
    check(f.live.size() == CAP, "cap contexts resident after the cycle");
    check(f.evicted.size() == static_cast<size_t>(4 * shapes) - CAP, "exactly one eviction per miss past the cap");
}

void test_exhaustion_evicts_one() {
    std::fprintf(stderr, "[test] slot exhaustion evicts one victim and retries\n");
    Fake f;
    for (int i = 0; i < 10; ++i) {
        f.acquire(name(i), 14);
    }
    f.device_slots = 10; // FA/T2 contexts occupy the rest of the device
    const uint64_t before = ev_count();
    f.acquire(name(50), 14);
    check(f.evicted.size() == 1 && f.evicted[0] == name(0), "exactly the LRU context was evicted");
    check(f.live.size() == 10, "nine other T1 contexts stay resident");
    check(f.evict_all_calls == 0, "evict-all not needed");
    check(f.open_calls == 10 + 2, "two open attempts for the new shape");
    check(ev_count() - before == 1, "counted once");
}

void test_backstop_evict_all() {
    std::fprintf(stderr, "[test] evict-all is the backstop after a single eviction did not help\n");
    Fake f;
    for (int i = 0; i < 6; ++i) {
        f.acquire(name(i), 14);
    }
    f.fail_next_opens = 2; // the first attempt and the retry after one eviction both fail
    f.acquire(name(77), 14);
    check(f.evicted.size() == 1 && f.evicted[0] == name(0), "one LRU victim tried first");
    check(f.evict_all_calls == 1, "evict-all called exactly once");
    check(f.lru.size() == 1 && f.lru[0] == name(77), "only the new context is resident afterwards");
}

void test_hopeless_open_is_bounded() {
    std::fprintf(stderr, "[test] a hopeless open costs at most three attempts\n");
    Fake f;
    for (int i = 0; i < 14; ++i) {
        f.acquire(name(i), 14);
    }
    const int open_before = f.open_calls;
    f.fail_next_opens = 1000;
    bool threw = false;
    try {
        f.acquire(name(500), 14);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw, "the final failure propagates");
    check(f.open_calls - open_before == 3, "three attempts: first, after one eviction, after evict-all");
    check(f.evict_all_calls == 1, "evict-all once");
    check(f.lru.empty(), "no stale LRU entry for the failed path");

    // Empty LRU + failure: no victim to evict, straight to the backstop.
    Fake g;
    g.fail_next_opens = 1000;
    threw = false;
    try {
        g.acquire(name(1), 14);
    } catch (const std::exception &) {
        threw = true;
    }
    check(threw && g.open_calls == 2 && g.evict_all_calls == 1, "empty LRU: first attempt + one backstop retry");
}

// ---------------------------------------------------------------------------
// (c) gate scan counter
// ---------------------------------------------------------------------------
class EnvScope {
public:
    EnvScope(const char * name, const char * value) : name_(name) {
        if (const char * old = std::getenv(name)) {
            had_ = true;
            old_ = old;
        }
        if (value) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
        xdna::XdnaConfig::reload_from_env();
    }
    ~EnvScope() {
        if (had_) {
            ::setenv(name_, old_.c_str(), 1);
        } else {
            ::unsetenv(name_);
        }
        xdna::XdnaConfig::reload_from_env();
    }
    EnvScope(const EnvScope &)             = delete;
    EnvScope & operator=(const EnvScope &) = delete;

private:
    const char * name_;
    bool         had_ = false;
    std::string  old_;
};

void test_gate_scans_once() {
    std::fprintf(stderr, "[test] the shape gate scans once per key, not once per evaluation\n");

    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / ("xdna_t1_lru_" + std::to_string(::getpid()));
    std::error_code ec;
    fs::create_directories(tmp, ec);

    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);
    EnvScope prof("GGML_XDNA_PROFILE", nullptr);
    EnvScope cache("GGML_XDNA_CACHE_DIR", tmp.c_str());
    EnvScope pdir("GGML_XDNA_PROFILE_DIR", tmp.c_str());
    EnvScope ttl("GGML_XDNA_GATE_NEG_TTL_MS", "600000"); // negatives stay cached for the whole test

    for (const char * stem : { "q4k_m256_n384_k2304" }) {
        std::ofstream((tmp / (std::string(stem) + ".xclbin")).string());
        std::ofstream((tmp / (std::string(stem) + ".insts.bin")).string());
    }

    xdna::XdnaDeviceContext dev_ctx;
    dev_ctx.xrt_available = false;
    xdna::XdnaExecEngine engine(&dev_ctx);

    ggml_init_params params = { 16u * 1024u * 1024u, nullptr, /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(params);
    auto mm = [&](ggml_type type, int64_t K, int64_t N) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 64);
        return ggml_mul_mat(ctx, w, x);
    };
    ggml_tensor * with_bundle = mm(GGML_TYPE_Q4_K, 2304, 384); // outside the default tile: needs a scan
    ggml_tensor * no_bundle   = mm(GGML_TYPE_F16, 1152, 384);

    const uint64_t s0 = xdna::xdna_counters().t1_scan_calls.load();
    bool nk = false;
    for (int i = 0; i < 200; ++i) {
        nk = false;
        check(engine.supports_mul_mat_shape(with_bundle, &nk) && !nk, "bundled shape accepted on every evaluation");
    }
    const uint64_t s1 = xdna::xdna_counters().t1_scan_calls.load();
    check(s1 - s0 == 1, "200 evaluations of a bundled shape cost exactly one filesystem scan");

    for (int i = 0; i < 200; ++i) {
        nk = false;
        check(!engine.supports_mul_mat_shape(no_bundle, &nk) && nk, "unbundled shape rejected on every evaluation");
    }
    const uint64_t s2 = xdna::xdna_counters().t1_scan_calls.load();
    check(s2 - s1 == 1, "200 evaluations of an unbundled shape cost exactly one scan (negative cached)");

    ggml_free(ctx);
    fs::remove_all(tmp, ec);
}

// ---------------------------------------------------------------------------
// (d) stats JSON gate
// ---------------------------------------------------------------------------
std::string read_file_text(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

bool json_u64(const std::string & text, const char * key, uint64_t & value) {
    const std::string pat = std::string("\"") + key + "\": ";
    const size_t      pos = text.find(pat);
    if (pos == std::string::npos) {
        return false;
    }
    value = std::strtoull(text.c_str() + pos + pat.size(), nullptr, 10);
    return true;
}

std::string dump(const std::string & path) {
    xdna::xdna_stats_init();
    xdna::xdna_stats_set_v2_mode("off"); // bumps the generation so the dump is not skipped
    xdna::xdna_stats_dump();
    return read_file_text(path);
}

void test_stats_gate() {
    std::fprintf(stderr, "[test] backend counters are reported only behind the staging gate\n");

    EnvScope prof("GGML_XDNA_PROFILE", nullptr);
    EnvScope mode("GGML_XDNA_MODE", nullptr);
    EnvScope t2("GGML_XDNA_ALLOW_T2", nullptr);
    EnvScope v2("GGML_XDNA_V2_COEXEC", nullptr);

    const std::string path = std::string("test_t1_lru_stats_") + std::to_string(::getpid()) + ".json";
    EnvScope out("GGML_XDNA_STATS_OUT", path.c_str());

    {
        EnvScope staging("GGML_XDNA_STATS_STAGING", nullptr);
        const std::string json = dump(path);
        std::remove(path.c_str());
        check(!json.empty(), "stats JSON written (default env)");
        check(json.find("t1_ctx_evictions") == std::string::npos, "default JSON has no t1_ctx_evictions");
        check(json.find("t2_stream_hits") == std::string::npos, "default JSON has no t2_ stream counters");
        check(json.find("t1_scan_calls") == std::string::npos, "default JSON has no t1_scan_calls");
    }
    {
        EnvScope staging("GGML_XDNA_STATS_STAGING", "1");
        // Drive the real counters through the policy, then compare with the document.
        Fake f;
        for (int i = 0; i < 16; ++i) {
            f.acquire(name(i), 14);
        }
        const uint64_t want_ev = xdna::xdna_counters().t1_ctx_evictions.load();
        const std::string json = dump(path);
        std::remove(path.c_str());
        uint64_t v = 0;
        check(json_u64(json, "t1_ctx_evictions", v) && v == want_ev && v >= 2, "t1_ctx_evictions reported and current");
        for (const char * k : { "t1_evict_all_calls", "t1_xclbin_registrations", "t1_scan_calls", "t2_seq_hits",
                                "t2_seq_misses", "t2_stream_hits", "t2_stream_misses", "t2_inst_sync_skips" }) {
            check(json_u64(json, k, v), k);
        }
        check(json.find("\"per_shape\"") != std::string::npos, "per_shape still present");
    }
}

} // namespace

int main() {
    test_cap_evicts_only_lru();
    test_cyclic_pattern_never_flushes();
    test_exhaustion_evicts_one();
    test_backstop_evict_all();
    test_hopeless_open_is_bounded();
    test_gate_scans_once();
    test_stats_gate();

    std::fprintf(stderr, "\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
