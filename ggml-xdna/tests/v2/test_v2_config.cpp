// ggml-xdna v2 — CTest suite: v2 configuration (WP-06).
//
// Covers coexec_config_from_env over a setenv/unsetenv matrix (defaults, valid values, the
// clamps from §3.3, invalid mode => OFF plus exactly one warning) and checks that the weak
// factory defaults exist and are callable.
//
// The weak definitions of make_cpu_coengine / make_vk_coengine live in
// src/v2/xdna-v2-config.cpp; if WP-05 / WP-11 provide strong ones, they win at link time and
// these assertions must stay agnostic about which one is linked in.

#include "xdna-coexec.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>

namespace {

int g_checks   = 0;
int g_failures = 0;

void expect(bool cond, const char * label) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s\n", label);
    }
}

void expect_eq_i64(const char * label, int64_t got, int64_t want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %lld want %lld\n", label,
                     static_cast<long long>(got), static_cast<long long>(want));
    }
}

void expect_eq_str(const char * label, const std::string & got, const char * want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got '%s' want '%s'\n", label, got.c_str(), want);
    }
}

void set_env(const char * name, const char * value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

void clear_v2_env() {
    set_env("GGML_XDNA_V2_COEXEC", nullptr);
    set_env("GGML_XDNA_V2_SPLIT_TABLE", nullptr);
    set_env("GGML_XDNA_V2_CPU_THREADS", nullptr);
    set_env("GGML_XDNA_V2_REPLICA_MB", nullptr);
    set_env("GGML_XDNA_V2_REPLICA_MATCH", nullptr);
}

// Captures what a call writes to stderr, and counts lines carrying "[ggml-xdna]" WARN-style
// output. Used to pin the invalid-mode contract to exactly one warning.
class StderrCapture {
public:
    StderrCapture() : file_(std::tmpfile()) {
        if (file_ == nullptr) {
            return;
        }
        saved_ = dup(STDERR_FILENO);
        if (saved_ < 0) {
            std::fclose(file_);
            file_ = nullptr;
            return;
        }
        fflush(stderr);
        dup2(fileno(file_), STDERR_FILENO);
    }

    ~StderrCapture() { finish(); }

    std::string finish() {
        if (file_ == nullptr) {
            return std::string();
        }
        fflush(stderr);
        dup2(saved_, STDERR_FILENO);
        close(saved_);
        saved_ = -1;

        std::rewind(file_);
        std::string text;
        char buf[512];
        size_t n = 0;
        while ((n = std::fread(buf, 1, sizeof(buf), file_)) > 0) {
            text.append(buf, n);
        }
        std::fclose(file_);
        file_ = nullptr;
        return text;
    }

private:
    FILE * file_  = nullptr;
    int    saved_ = -1;
};

size_t count_occurrences(const std::string & haystack, const std::string & needle) {
    size_t count = 0;
    size_t pos   = 0;
    while ((pos = haystack.find(needle, pos)) != std::string::npos) {
        ++count;
        pos += needle.size();
    }
    return count;
}

} // namespace

// ---------------------------------------------------------------------------
// Defaults
// ---------------------------------------------------------------------------
void test_defaults() {
    clear_v2_env();
    const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();

    expect(cfg.mode == xdna::v2::CoexecConfig::Mode::OFF, "default mode is OFF");
    expect(cfg.split_table_path.empty(), "default split table path empty");
    expect_eq_i64("default cpu_threads", cfg.cpu_threads, 4);
    expect(cfg.replica_bytes == 0, "default replica_bytes is 0");
    expect_eq_str("default replica_match", cfg.replica_match, "ffn_up");
}

// ---------------------------------------------------------------------------
// Mode matrix
// ---------------------------------------------------------------------------
void test_mode_matrix() {
    struct Case {
        const char * value;
        xdna::v2::CoexecConfig::Mode mode;
        bool warns;
        const char * label;
    };
    const Case cases[] = {
        {"off", xdna::v2::CoexecConfig::Mode::OFF, false, "off"},
        {"cpu", xdna::v2::CoexecConfig::Mode::CPU, false, "cpu"},
        {"vulkan", xdna::v2::CoexecConfig::Mode::VULKAN, false, "vulkan"},
        {"OFF", xdna::v2::CoexecConfig::Mode::OFF, false, "OFF (upper)"},
        {"Cpu", xdna::v2::CoexecConfig::Mode::CPU, false, "Cpu (mixed)"},
        {"VuLkAn", xdna::v2::CoexecConfig::Mode::VULKAN, false, "VuLkAn (mixed)"},
        {"gpu", xdna::v2::CoexecConfig::Mode::OFF, true, "invalid -> OFF + warning"},
        {"", xdna::v2::CoexecConfig::Mode::OFF, false, "empty -> default OFF"},
    };

    for (const Case & c : cases) {
        clear_v2_env();
        set_env("GGML_XDNA_V2_COEXEC", c.value);

        std::string captured;
        xdna::v2::CoexecConfig cfg;
        {
            StderrCapture capture;
            cfg = xdna::v2::coexec_config_from_env();
            captured = capture.finish();
        }

        ++g_checks;
        if (cfg.mode != c.mode) {
            ++g_failures;
            std::fprintf(stderr, "  [FAIL] mode case '%s': wrong mode\n", c.label);
        }

        const size_t warnings = count_occurrences(captured, "[ggml-xdna]");
        if (c.warns) {
            expect_eq_i64("invalid mode warning count", static_cast<int64_t>(warnings), 1);
        } else {
            expect_eq_i64("valid mode warning count", static_cast<int64_t>(warnings), 0);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU threads clamp: 1..64, default 4
// ---------------------------------------------------------------------------
void test_cpu_threads() {
    struct Case {
        const char * value;
        int          want;
        const char * label;
    };
    const Case cases[] = {
        {"1", 1, "cpu_threads 1"},
        {"8", 8, "cpu_threads 8"},
        {"64", 64, "cpu_threads 64"},
        {"0", 1, "cpu_threads 0 clamps to 1"},
        {"65", 64, "cpu_threads 65 clamps to 64"},
        {"-5", 1, "cpu_threads negative clamps to 1"},
        {"abc", 4, "cpu_threads non-numeric -> default"},
        {"12x", 4, "cpu_threads trailing junk -> default"},
    };

    for (const Case & c : cases) {
        clear_v2_env();
        set_env("GGML_XDNA_V2_CPU_THREADS", c.value);
        const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();
        expect_eq_i64(c.label, cfg.cpu_threads, c.want);
    }
}

// ---------------------------------------------------------------------------
// Replica MB: 0..16384, scaled to bytes
// ---------------------------------------------------------------------------
void test_replica_mb() {
    struct Case {
        const char * value;
        size_t       want_bytes;
        const char * label;
    };
    const Case cases[] = {
        {"0", 0, "replica 0 MB"},
        {"1", 1ULL << 20, "replica 1 MB"},
        {"1024", 1024ULL << 20, "replica 1024 MB"},
        {"16384", 16384ULL << 20, "replica 16384 MB"},
        {"20000", 16384ULL << 20, "replica above max clamps"},
        {"-1", 0, "replica negative clamps to 0"},
        {"nope", 0, "replica non-numeric -> default 0"},
    };

    for (const Case & c : cases) {
        clear_v2_env();
        set_env("GGML_XDNA_V2_REPLICA_MB", c.value);
        const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();
        ++g_checks;
        if (cfg.replica_bytes != c.want_bytes) {
            ++g_failures;
            std::fprintf(stderr, "  [FAIL] %s: got %zu want %zu\n", c.label, cfg.replica_bytes,
                         c.want_bytes);
        }
    }
}

// ---------------------------------------------------------------------------
// Paths and match substrings
// ---------------------------------------------------------------------------
void test_paths_and_match() {
    clear_v2_env();
    set_env("GGML_XDNA_V2_SPLIT_TABLE", "/tmp/v2-split.tsv");
    set_env("GGML_XDNA_V2_REPLICA_MATCH", "ffn_gate");
    {
        const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();
        expect_eq_str("split_table_path set", cfg.split_table_path, "/tmp/v2-split.tsv");
        expect_eq_str("replica_match overridden", cfg.replica_match, "ffn_gate");
    }

    clear_v2_env();
    set_env("GGML_XDNA_V2_SPLIT_TABLE", "");
    set_env("GGML_XDNA_V2_REPLICA_MATCH", "");
    {
        const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();
        expect(cfg.split_table_path.empty(), "empty split table path stays empty");
        expect_eq_str("empty replica_match -> default", cfg.replica_match, "ffn_up");
    }

    clear_v2_env();
}

// ---------------------------------------------------------------------------
// Weak factory defaults are reachable. A strong definition may replace them, so only
// callability is asserted here.
// ---------------------------------------------------------------------------
void test_factories_link() {
    clear_v2_env();
    const xdna::v2::CoexecConfig cfg = xdna::v2::coexec_config_from_env();

    // With no co-engine WP linked in, these are the WP-06 weak defaults (nullptr). If a
    // strong engine is linked, the call must still be safe; destroy immediately either way.
    std::unique_ptr<xdna::v2::CoEngine> cpu = xdna::v2::make_cpu_coengine(cfg.cpu_threads);
    std::unique_ptr<xdna::v2::CoEngine> vk  = xdna::v2::make_vk_coengine(cfg);
    expect(true, "factories are callable");

    if (cpu != nullptr) {
        expect(cpu->name() != nullptr, "cpu co-engine reports a name");
    }
    if (vk != nullptr) {
        expect(vk->name() != nullptr, "vk co-engine reports a name");
    }
}

int main() {
    test_defaults();
    test_mode_matrix();
    test_cpu_threads();
    test_replica_mb();
    test_paths_and_match();
    test_factories_link();

    if (g_failures == 0) {
        std::printf("test_v2_config: %d checks OK\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "test_v2_config: %d/%d checks failed\n", g_failures, g_checks);
    return 1;
}
