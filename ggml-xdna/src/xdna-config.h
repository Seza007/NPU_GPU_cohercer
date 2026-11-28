// ggml-xdna — model-targeted profile configuration and live dispatch telemetry.
//
// Environment (parsed by XdnaConfig::from_env, src/ggml-xdna.cpp):
//   GGML_XDNA_PROFILE      auto (default) | qwen38-27b | qwen35-9b | qwen25-1.5b | inkling2-mini | off
//   GGML_XDNA_PROFILE_DIR  extra bundle directory, searched before <cache>/profiles/<profile>/
//   GGML_XDNA_FAST_MATH    0 | 1; unset -> 1 for a named profile (qwen38-27b, qwen35-9b,
//                          qwen25-1.5b, inkling2-mini), 0 for auto / off
//   GGML_XDNA_ALLOW_T2     1 -> permit the legacy host-generated T2 stream path
//   GGML_XDNA_STATS        1 -> log a summary to stderr at backend free / process exit
//   GGML_XDNA_STATS_OUT    path -> write the counters as JSON at the same points
//
// T1 (precompiled IRON bundles) is active only when GGML_XDNA_MODE=accel and the profile is
// not "off". With GGML_XDNA_MODE unset the profile settings have no effect.
#pragma once

#include <cstdint>
#include <string>

namespace xdna {

struct XdnaT1Config {
    std::string profile     = "auto";
    std::string profile_dir;           // GGML_XDNA_PROFILE_DIR
    bool        fast_math   = false;
    bool        allow_t2    = false;
    bool        stats       = false;
    std::string stats_out;

    bool telemetry_enabled() const noexcept { return stats || !stats_out.empty(); }
};

// ----------------------------------------------------------------------------
// Process-wide telemetry (implemented in src/xdna-exec.cpp). Every recorder is
// thread-safe and does nothing unless GGML_XDNA_STATS or GGML_XDNA_STATS_OUT is set.
// ----------------------------------------------------------------------------
struct XdnaT1OpRecord {
    const char * dtype     = "";   // q4k | q5k | q6k | bf16 | f16
    int64_t      n         = 0;
    int64_t      k         = 0;
    uint64_t     slices    = 0;    // completed XRT runs
    uint64_t     flops     = 0;    // 2 * M_real * N * K (times the dst batch dims)
    uint64_t     wall_ns   = 0;    // staging + sync + run + unstage
    uint64_t     kernel_ns = 0;    // run.start() .. wait2() only
};

// Registers the atexit dump when telemetry is enabled. Idempotent.
void xdna_stats_init() noexcept;
void xdna_stats_record_t1(const XdnaT1OpRecord & rec) noexcept;
void xdna_stats_record_fallback(bool no_bundle, uint64_t count = 1) noexcept;
void xdna_stats_record_hw_fault() noexcept;
// Logs / writes the cumulative counters. Skipped when nothing changed since the last dump.
void xdna_stats_dump() noexcept;

} // namespace xdna
