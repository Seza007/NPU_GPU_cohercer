// ggml-xdna — CTest suite: test_max_m_gate
//
// Per-dtype max-M ACCEL routing gate for dense MUL_MAT. M is the token row count of the
// activation (src1->ne[1]). The T1 q6k kernel is dequant-bound (cost scales with weight bytes,
// not M), so for prefill-sized M the in-process CPU path beats it. The gate is opt-in via
// GGML_XDNA_T1_MAX_M (global) and GGML_XDNA_T1_MAX_M_<Q4K|Q5K|Q6K> (per dtype, wins over the
// global, including an explicit 0). 0 / unset = no limit.
//
// Like the N gate (test_min_n_gate) it must NOT be enforced in supports_op: a rejected op would
// let the scheduler offload the XDNA_Host weight to Vulkan. It is enforced only when
// graph_compute picks a route, so a gated node stays on the in-process HAX CPU backend.
//
//   (a) gate unset       -> predicate inert, supports_op unchanged
//   (b) supports_op      -> byte-for-byte identical with and without the gate
//   (c) predicate        -> boundary (M == max not gated, M == max+1 gated), per-type, N-independent
//   (d) per-type env     -> parsing, override-wins-over-global, explicit 0 disables
//   (e) invalid values   -> ignored, decisions identical to unset
//   (f) graph routing    -> a gated MUL_MAT is still claimed and graph_compute runs it on HAX
//
// Metadata only for (a)-(e): a no_alloc ggml context plus the registered XDNA device; no XRT
// dispatch, no tensor payloads and no model load. (f) allocates one tiny XDNA_Host weight.

#include "ggml-xdna.h"
#include "xdna_common.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include "xdna-config.h"

#include <unistd.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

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

struct EnvVar {
    const char * name;
    const char * value; // nullptr = unset
};

#define XDNA_MAXM_ENV_UNSET                                                                         \
    EnvVar{"GGML_XDNA_T1_MAX_M", nullptr}, EnvVar{"GGML_XDNA_T1_MAX_M_Q4K", nullptr},               \
        EnvVar{"GGML_XDNA_T1_MAX_M_Q5K", nullptr}, EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", nullptr},      \
        EnvVar{"GGML_XDNA_MIN_N", nullptr}

// Applies env vars for its scope, restores the process environment and reloads XdnaConfig on
// destruction (same pattern as test_min_n_gate).
class EnvGuard {
public:
    EnvGuard(std::initializer_list<EnvVar> vars) {
        for (const EnvVar & v : vars) {
            save_and_set(v);
        }
        xdna::XdnaConfig::reload_from_env();
    }

    EnvGuard(const EnvGuard &) = delete;
    EnvGuard & operator=(const EnvGuard &) = delete;

    ~EnvGuard() {
        for (const Saved & s : saved_) {
            if (s.had) {
                setenv(s.name.c_str(), s.value.c_str(), 1);
            } else {
                unsetenv(s.name.c_str());
            }
        }
        xdna::XdnaConfig::reload_from_env();
    }

private:
    struct Saved {
        std::string name;
        std::string value;
        bool        had = false;
    };

    void save_and_set(const EnvVar & v) {
        const std::string name = v.name;
        bool already = false;
        for (const Saved & s : saved_) {
            if (s.name == name) {
                already = true;
                break;
            }
        }
        if (!already) {
            Saved s;
            s.name       = name;
            const char * old = std::getenv(name.c_str());
            s.had        = old != nullptr;
            s.value      = old ? old : "";
            saved_.push_back(std::move(s));
        }
        if (v.value != nullptr) {
            setenv(name.c_str(), v.value, 1);
        } else {
            unsetenv(name.c_str());
        }
    }

    std::vector<Saved> saved_;
};

ggml_context * make_ctx(size_t bytes = 8u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

ggml_backend_dev_t xdna_dev0() {
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, 0);
}

// Dense MUL_MAT with weight [K, N] and activation [K, M] (M = token rows = src1->ne[1]).
ggml_tensor * make_matmul(ggml_context * ctx, ggml_type type, int64_t K, int64_t N, int64_t M) {
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    return ggml_mul_mat(ctx, w, x);
}

bool claims_matmul(ggml_backend_dev_t dev, ggml_context * ctx, ggml_type type, int64_t K, int64_t N, int64_t M) {
    return ggml_backend_dev_supports_op(dev, make_matmul(ctx, type, K, N, M));
}

// The predicate under test, fed M exactly as graph_compute does (src1->ne[1] in ACCEL mode).
bool above_gate(ggml_context * ctx, ggml_type type, int64_t K, int64_t N, int64_t M) {
    ggml_tensor * y = make_matmul(ctx, type, K, N, M);
    return xdna::mul_mat_m_above_gate(xdna::XdnaConfig::get(), y, y->src[1]->ne[1]);
}

void test_default_unchanged(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] unset gate is inert\n");
    EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}});

    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.max_m == 0, "(a) global max_m defaults to 0");
    check(cfg.max_m_override_count == 0, "(a) no per-dtype overrides parsed");
    check(!cfg.max_m_enabled(), "(a) gate not enabled");
    check(cfg.max_m_for(GGML_TYPE_Q6_K) == 0, "(a) q6k limit is 0");

    check(!above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 512), "(a) ungated Q6_K M=512");
    check(!above_gate(ctx, GGML_TYPE_Q4_K, 1536, 1536, 4096), "(a) ungated Q4_K M=4096");
    check(claims_matmul(dev, ctx, GGML_TYPE_Q6_K, 1536, 1536, 512), "(a) Q6_K M=512 claimed");
    check(!claims_matmul(dev, ctx, GGML_TYPE_Q6_K, 1536, 1536, 16), "(a) Q6_K M=16 below min_batch refused");
}

// supports_op must give the scheduler the same answer with and without the gate.
void test_supports_op_ignores_gate(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] supports_op is identical with and without the M gate\n");

    struct C { ggml_type type; int64_t K, N, M; };
    static const C cases[] = {
        { GGML_TYPE_Q4_K, 1536, 1536, 512 },
        { GGML_TYPE_Q4_K, 1536, 1536, 64 },
        { GGML_TYPE_Q6_K, 1536, 1536, 512 },
        { GGML_TYPE_Q6_K, 1536, 4096, 128 },
        { GGML_TYPE_Q6_K, 1536, 1536, 16 },
    };
    const size_t n = sizeof(cases) / sizeof(cases[0]);

    std::vector<bool> unset(n, false);
    {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}});
        for (size_t i = 0; i < n; ++i) {
            unset[i] = claims_matmul(dev, ctx, cases[i].type, cases[i].K, cases[i].N, cases[i].M);
        }
    }
    {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"},
                    EnvVar{"GGML_XDNA_T1_MAX_M", "32"}, EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", "1"}});
        check(xdna::XdnaConfig::get().max_m_enabled(), "(b) gate enabled");
        for (size_t i = 0; i < n; ++i) {
            const bool got = claims_matmul(dev, ctx, cases[i].type, cases[i].K, cases[i].N, cases[i].M);
            check(got == unset[i], "(b) supports_op unchanged by the M gate");
        }
    }
}

void test_predicate(ggml_context * ctx) {
    std::fprintf(stderr, "[test] predicate boundary, per-dtype limits, N independence\n");
    EnvGuard g({
        XDNA_MAXM_ENV_UNSET,
        EnvVar{"GGML_XDNA_MODE", "accel"},
        EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", "128"},
    });
    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.max_m == 0, "(c) no global limit");
    check(cfg.max_m_for(GGML_TYPE_Q6_K) == 128, "(c) q6k limit parsed");
    check(cfg.max_m_for(GGML_TYPE_Q4_K) == 0, "(c) q4k has no limit");

    check(!above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 32), "(c) Q6_K M=32 stays on NPU");
    check(!above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 128), "(c) Q6_K M == max stays on NPU");
    check(above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 129), "(c) Q6_K M == max+1 goes to CPU");
    check(above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 512), "(c) Q6_K M=512 goes to CPU");
    check(above_gate(ctx, GGML_TYPE_Q6_K, 256, 64, 512), "(c) gate does not depend on N/K");
    check(!above_gate(ctx, GGML_TYPE_Q4_K, 1536, 1536, 512), "(c) Q4_K unaffected by the q6k limit");
    check(!above_gate(ctx, GGML_TYPE_Q5_K, 1536, 1536, 512), "(c) Q5_K unaffected by the q6k limit");

    // Non-MUL_MAT / null ops are never gated.
    ggml_tensor * a   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 64);
    ggml_tensor * add = ggml_add(ctx, a, a);
    check(!xdna::mul_mat_m_above_gate(cfg, add, 4096), "(c) non-MUL_MAT op is never gated");
    check(!xdna::mul_mat_m_above_gate(cfg, nullptr, 4096), "(c) null op is never gated");

    // Dtypes without a bundle family are not in the env table, so the global limit alone applies.
    check(!above_gate(ctx, GGML_TYPE_F16, 256, 64, 4096), "(c) F16 not gated without a global limit");
}

void test_env_parsing(ggml_context * ctx) {
    std::fprintf(stderr, "[test] env: global, override-wins, explicit 0\n");
    {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}, EnvVar{"GGML_XDNA_T1_MAX_M", "256"}});
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.max_m == 256, "(d) global limit parsed");
        check(cfg.max_m_for(GGML_TYPE_Q6_K) == 256, "(d) q6k falls back to global");
        check(cfg.max_m_for(GGML_TYPE_Q4_K) == 256, "(d) q4k falls back to global");
        check(above_gate(ctx, GGML_TYPE_Q4_K, 1536, 1536, 257), "(d) global limit gates Q4_K M=257");
        check(!above_gate(ctx, GGML_TYPE_Q4_K, 1536, 1536, 256), "(d) global limit allows Q4_K M=256");
        check(above_gate(ctx, GGML_TYPE_F16, 256, 64, 257), "(d) global limit gates any dtype");
    }
    {
        // Per-dtype override wins in both directions; explicit 0 turns the gate off for that dtype.
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}, EnvVar{"GGML_XDNA_T1_MAX_M", "256"},
                    EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", "64"}, EnvVar{"GGML_XDNA_T1_MAX_M_Q4K", "0"}});
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.max_m_override_count == 2, "(d) two overrides parsed");
        check(cfg.max_m_for(GGML_TYPE_Q6_K) == 64, "(d) q6k override wins over global");
        check(cfg.max_m_for(GGML_TYPE_Q4_K) == 0, "(d) q4k explicit 0 wins over global");
        check(cfg.max_m_for(GGML_TYPE_Q5_K) == 256, "(d) q5k still on global");
        check(above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 65), "(d) Q6_K gated at 65");
        check(!above_gate(ctx, GGML_TYPE_Q4_K, 1536, 1536, 4096), "(d) Q4_K never gated");
        check(above_gate(ctx, GGML_TYPE_Q5_K, 1536, 1536, 257), "(d) Q5_K gated by global");
    }
    {
        // The q4k/q6k limits the cohercer 27b preset would use.
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"},
                    EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", "31"}});
        check(above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 32), "(d) Q6_K limit 31 gates every min_batch-sized M");
    }
}

void test_invalid_values_ignored(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] invalid values are ignored\n");
    const char * bad[] = { "abc", "-5", "12x", "99999999999", " ", "1.5" };
    for (const char * v : bad) {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"},
                    EnvVar{"GGML_XDNA_LOG_LEVEL", "0"},
                    EnvVar{"GGML_XDNA_T1_MAX_M", v}, EnvVar{"GGML_XDNA_T1_MAX_M_Q6K", v}});
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        char label[160];
        std::snprintf(label, sizeof(label), "(e) invalid '%s' leaves the gate disabled", v);
        check(cfg.max_m == 0 && cfg.max_m_override_count == 0 && !above_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 512),
              label);
        check(claims_matmul(dev, ctx, GGML_TYPE_Q6_K, 1536, 1536, 512), "(e) supports_op unchanged");
    }
}

// Cumulative cpu_fallbacks_other from the telemetry JSON. The dump is skipped when nothing
// changed since the last one, so bump the (unrelated) no_bundle counter first to force a write.
uint64_t read_fallbacks_other() {
    const std::string path = std::string("test_max_m_gate_stats_") + std::to_string(::getpid()) + ".json";
    std::remove(path.c_str());
    setenv("GGML_XDNA_STATS", "1", 1);
    setenv("GGML_XDNA_STATS_OUT", path.c_str(), 1);
    xdna::XdnaConfig::reload_from_env();
    xdna::xdna_stats_init();
    xdna::xdna_stats_record_fallback(/*no_bundle=*/true, 1);
    xdna::xdna_stats_dump();
    std::ifstream f(path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::remove(path.c_str());
    const std::string pat = "\"cpu_fallbacks_other\":";
    const size_t pos = text.find(pat);
    if (pos == std::string::npos) {
        return UINT64_MAX;
    }
    return std::strtoull(text.c_str() + pos + pat.size(), nullptr, 10);
}

// Runs one F16 MUL_MAT (M=64) through graph_compute with the gate configured by the caller and
// returns how much cpu_fallbacks_other grew. F16 weights keep this free of quant bundles / XRT.
// A node routed to HAX by the max-M gate records cpu_fallbacks_other; an ungated node with no
// bundle records cpu_fallbacks_no_bundle instead, so the delta shows which path was taken.
bool run_f16_graph(ggml_backend_dev_t dev, bool expect_gated, uint64_t & other_delta) {
    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.accel_mode, "(f) ACCEL mode active");
    other_delta = 0;

    const int64_t K = 256;
    const int64_t N = 64;
    const int64_t M = 64; // >= min_batch, > max_m: only the M gate diverts it

    ggml_context * ctx = make_ctx(16u * 1024u * 1024u);
    check(ctx != nullptr, "(f) context created");
    if (ctx == nullptr) {
        return false;
    }
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    check(xdna::mul_mat_m_above_gate(cfg, y, M) == expect_gated, "(f) gate predicate matches the case");
    check(ggml_backend_dev_supports_op(dev, y), "(f) supports_op still claims the gated node");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    check(buft != nullptr, "(f) XDNA_Host buffer type");
    ggml_backend_buffer_t buf = buft ? ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft) : nullptr;
    check(buf != nullptr, "(f) XDNA_Host tensors allocated");
    if (buf == nullptr) {
        ggml_free(ctx);
        return false;
    }

    std::vector<float> wf(static_cast<size_t>(K * N));
    std::vector<float> xf(static_cast<size_t>(K * M));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            wf[static_cast<size_t>(n * K + k)] = 0.05f * std::sin(0.11f * float(n) + 0.07f * float(k));
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            xf[static_cast<size_t>(m * K + k)] = 0.8f * std::cos(0.013f * float(k) + 0.37f * float(m));
        }
    }
    std::vector<ggml_fp16_t> w16(wf.size());
    ggml_fp32_to_fp16_row(wf.data(), w16.data(), static_cast<int64_t>(w16.size()));
    ggml_backend_tensor_set(w, w16.data(), 0, w16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "(f) XDNA backend initialised");
    if (backend == nullptr) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    const uint64_t other_before = read_fallbacks_other();
    check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "(f) graph computes on HAX");
    const uint64_t other_after = read_fallbacks_other();
    other_delta = other_after >= other_before ? other_after - other_before : 0;

    std::vector<float> got(static_cast<size_t>(N * M), 0.0f);
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));
    double err_sq = 0.0;
    double ref_sq = 0.0;
    bool   finite = true;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref += double(ggml_fp16_to_fp32(w16[static_cast<size_t>(n * K + k)])) *
                       double(xf[static_cast<size_t>(m * K + k)]);
            }
            const float gv = got[static_cast<size_t>(m * N + n)];
            finite = finite && std::isfinite(gv);
            const double d = double(gv) - ref;
            err_sq += d * d;
            ref_sq += ref * ref;
        }
    }
    const double nmse = ref_sq > 0.0 ? err_sq / ref_sq : err_sq;
    char label[160];
    std::snprintf(label, sizeof(label), "(f) gated output matches the CPU reference (nmse %.3e)", nmse);
    check(finite && nmse < 1e-6, label);

    ggml_backend_free(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// (f) a gated MUL_MAT is still claimed by supports_op, graph_compute computes it on HAX, and
// the route is observable: gated -> cpu_fallbacks_other grows, ungated control -> it does not.
void test_graph_routing_gated(ggml_backend_dev_t dev) {
    std::fprintf(stderr, "[test] graph_compute keeps an M-gated MUL_MAT on the HAX fallback\n");
    uint64_t gated_delta = 0;
    {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}, EnvVar{"GGML_XDNA_T1_MAX_M", "32"}});
        check(xdna::XdnaConfig::get().max_m == 32, "(f) gate active");
        run_f16_graph(dev, /*expect_gated=*/true, gated_delta);
    }
    uint64_t control_delta = 0;
    {
        EnvGuard g({XDNA_MAXM_ENV_UNSET, EnvVar{"GGML_XDNA_MODE", "accel"}});
        run_f16_graph(dev, /*expect_gated=*/false, control_delta);
    }
    check(gated_delta == 1, "(f) gated node recorded as cpu_fallbacks_other");
    check(control_delta == 0, "(f) ungated control does not record cpu_fallbacks_other");
}

} // namespace

int main() {
    ggml_backend_dev_t dev = xdna_dev0();
    if (dev == nullptr) {
        std::fprintf(stderr, "test_max_m_gate: no XDNA device registered; skipping\n");
        return 77; // CTest SKIP_RETURN_CODE
    }
    ggml_context * ctx = make_ctx();
    if (ctx == nullptr) {
        std::fprintf(stderr, "test_max_m_gate: ggml_init failed\n");
        return 1;
    }

    test_default_unchanged(dev, ctx);
    test_supports_op_ignores_gate(dev, ctx);
    test_predicate(ctx);
    test_env_parsing(ctx);
    test_invalid_values_ignored(dev, ctx);
    test_graph_routing_gated(dev);

    ggml_free(ctx);
    std::fprintf(stderr, "test_max_m_gate: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
