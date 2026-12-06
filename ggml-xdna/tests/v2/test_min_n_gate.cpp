// ggml-xdna — CTest suite: test_min_n_gate
//
// V3-R2: N-aware ACCEL routing gate for dense MUL_MAT. N is the weight row count / output
// width (src0->ne[1]), i.e. the "n" of the per-shape stats keys q4k_n256_k1536; K is
// src0->ne[0]. The gate is opt-in via GGML_XDNA_MIN_N (default 0 = disabled) with optional
// per-quant overrides GGML_XDNA_MIN_N_<TYPE> (e.g. GGML_XDNA_MIN_N_Q6_K); an override wins
// over the global value, including a 0 that disables the gate for that quant.
//
// Review finding R2-1: the gate must NOT be enforced in supports_op. A rejected op leaves
// XDNA's graph partition and Vulkan's op_offload pass may copy the XDNA_Host weight into its
// compute buffers. The gate is enforced only when graph_compute picks a route, so a gated
// node stays NodeRoute::HAX_OR_SKIP and runs on the in-process HAX CPU backend.
//
//   (a) gate unset    -> identical ACCEL decisions across small/large N (no regression)
//   (b) supports_op   -> byte-for-byte identical with and without GGML_XDNA_MIN_N
//   (c) predicate     -> boundary, N-vs-K, per-type overrides and explicit 0
//   (d) invalid value -> ignored (with a warning), decisions identical to unset
//   (e) IGPU mode     -> supports_op is unchanged (the gate is ACCEL route-only)
//   (f) graph routing -> a gated MUL_MAT is still claimed and graph_compute runs it on HAX
//
// Metadata only for (a)-(e): a no_alloc ggml context plus the registered XDNA device; no XRT
// dispatch, no tensor payloads and no model load. (f) allocates one tiny XDNA_Host weight.

#include "ggml-xdna.h"
#include "xdna_common.hpp"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Every gate env var (global + the per-quant overrides this build understands).
struct EnvVar {
    const char * name;
    const char * value; // nullptr = unset
};

#define XDNA_GATE_ENV_UNSET                                                                       \
    EnvVar{"GGML_XDNA_MIN_N", nullptr}, EnvVar{"GGML_XDNA_MIN_N_Q4_K", nullptr},                  \
        EnvVar{"GGML_XDNA_MIN_N_Q5_K", nullptr}, EnvVar{"GGML_XDNA_MIN_N_Q6_K", nullptr},         \
        EnvVar{"GGML_XDNA_MIN_N_Q4_0", nullptr}, EnvVar{"GGML_XDNA_MIN_N_Q8_0", nullptr},         \
        EnvVar{"GGML_XDNA_MIN_N_BF16", nullptr}, EnvVar{"GGML_XDNA_MIN_N_F16", nullptr}

// Applies one or more env vars for its scope, then restores the process environment and
// reloads XdnaConfig on destruction (same pattern as test_moe_claim).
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
            s.name      = name;
            const char * old = std::getenv(name.c_str());
            s.had       = old != nullptr;
            s.value     = old ? old : "";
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

// Dense MUL_MAT with weight [K, N] (weight rows = N) and activation [K, M].
ggml_tensor * make_matmul(ggml_context * ctx, ggml_type type, int64_t K, int64_t N, int64_t M) {
    ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    return ggml_mul_mat(ctx, w, x);
}

bool claims_matmul(ggml_backend_dev_t dev, ggml_context * ctx,
                   ggml_type type, int64_t K, int64_t N, int64_t M) {
    return ggml_backend_dev_supports_op(dev, make_matmul(ctx, type, K, N, M));
}

// The gate predicate under test (header-visible, hidden in the .so).
bool below_gate(ggml_context * ctx, ggml_type type, int64_t K, int64_t N, int64_t M) {
    ggml_tensor * y = make_matmul(ctx, type, K, N, M);
    return xdna::mul_mat_n_below_gate(xdna::XdnaConfig::get(), y);
}

struct Case {
    ggml_type type;
    int64_t   K;
    int64_t   N;
    int64_t   M;
    bool      want;
    const char * what;
};

// supports_op cases: the expected ACCEL admission with the gate UNSET.
void run_claim_cases(ggml_backend_dev_t dev, ggml_context * ctx, const Case * cases, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const Case & c = cases[i];
        const bool got = claims_matmul(dev, ctx, c.type, c.K, c.N, c.M);
        if (got != c.want) {
            std::fprintf(stderr, "    %s: got %d want %d (type=%s K=%lld N=%lld M=%lld)\n",
                         c.what, int(got), int(c.want),
                         ggml_type_name(c.type),
                         static_cast<long long>(c.K), static_cast<long long>(c.N),
                         static_cast<long long>(c.M));
        }
        check(got == c.want, c.what);
    }
}

// Predicate cases: whether mul_mat_n_below_gate() refuses the node.
void run_gate_cases(ggml_context * ctx, const Case * cases, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        const Case & c = cases[i];
        const bool got = below_gate(ctx, c.type, c.K, c.N, c.M);
        if (got != c.want) {
            std::fprintf(stderr, "    %s: got %d want %d (type=%s K=%lld N=%lld M=%lld)\n",
                         c.what, int(got), int(c.want),
                         ggml_type_name(c.type),
                         static_cast<long long>(c.K), static_cast<long long>(c.N),
                         static_cast<long long>(c.M));
        }
        check(got == c.want, c.what);
    }
}

void test_default_unchanged(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] unset gate keeps the historical ACCEL decision\n");

    EnvGuard g({
        XDNA_GATE_ENV_UNSET,
        EnvVar{"GGML_XDNA_MODE", "accel"},
    });

    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.accel_mode, "config reports ACCEL mode");
    check(cfg.min_n == 0, "MIN_N unset parses to 0 (disabled)");
    check(cfg.min_n_override_count == 0, "no per-quant overrides parsed");

    static const Case cases[] = {
        { GGML_TYPE_Q4_K, 1536, 256,  512, true,  "(a) Q4_K N=256 M=512 claimed" },
        { GGML_TYPE_Q4_K, 1536, 512,  512, true,  "(a) Q4_K N=512 M=512 claimed" },
        { GGML_TYPE_Q4_K, 1536, 1024, 512, true,  "(a) Q4_K N=1024 M=512 claimed" },
        { GGML_TYPE_Q4_K, 1536, 1536, 512, true,  "(a) Q4_K N=1536 M=512 claimed" },
        { GGML_TYPE_Q4_K, 8960, 1536, 512, true,  "(a) Q4_K K=8960 N=1536 claimed" },
        { GGML_TYPE_Q4_K, 256,  8960, 512, true,  "(a) Q4_K K=256 N=8960 claimed" },
        { GGML_TYPE_Q6_K, 1536, 256,  512, true,  "(a) Q6_K N=256 M=512 claimed" },
        { GGML_TYPE_Q6_K, 1536, 1536, 512, true,  "(a) Q6_K N=1536 M=512 claimed" },
        { GGML_TYPE_Q4_K, 1536, 256,  16,  false, "(a) Q4_K below min_batch still refused" },
        { GGML_TYPE_Q6_K, 1536, 1536, 16,  false, "(a) Q6_K below min_batch still refused" },
    };
    run_claim_cases(dev, ctx, cases, sizeof(cases) / sizeof(cases[0]));

    // The predicate is inert with no threshold configured.
    static const Case gate_cases[] = {
        { GGML_TYPE_Q4_K, 1536, 256,  512, false, "(a) ungated Q4_K N=256" },
        { GGML_TYPE_Q6_K, 1536, 1536, 512, false, "(a) ungated Q6_K N=1536" },
    };
    run_gate_cases(ctx, gate_cases, sizeof(gate_cases) / sizeof(gate_cases[0]));
}

// Review finding R2-1: the scheduler must see exactly the same supports_op answer with and
// without the gate, otherwise a rejected host-weight op can be moved onto Vulkan.
void test_supports_op_ignores_gate(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] supports_op is identical with and without GGML_XDNA_MIN_N\n");

    static const Case cases[] = {
        { GGML_TYPE_Q4_K, 1536, 32,   512, true,  "(b) Q4_K N=32" },
        { GGML_TYPE_Q4_K, 1536, 128,  512, true,  "(b) Q4_K N=128" },
        { GGML_TYPE_Q4_K, 1536, 256,  512, true,  "(b) Q4_K N=256" },
        { GGML_TYPE_Q4_K, 1536, 1024, 512, true,  "(b) Q4_K N=1024" },
        { GGML_TYPE_Q6_K, 1536, 256,  512, true,  "(b) Q6_K N=256" },
        { GGML_TYPE_Q6_K, 1536, 4096, 512, true,  "(b) Q6_K N=4096" },
        { GGML_TYPE_Q4_K, 1536, 512,  16,  false, "(b) Q4_K below min_batch" },
    };
    const size_t n = sizeof(cases) / sizeof(cases[0]);

    std::vector<bool> unset_answers(n, false);
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
        });
        for (size_t i = 0; i < n; ++i) {
            unset_answers[i] = claims_matmul(dev, ctx, cases[i].type, cases[i].K, cases[i].N, cases[i].M);
        }
    }

    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "1024"},
            EnvVar{"GGML_XDNA_MIN_N_Q6_K", "4096"},
        });
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.min_n == 1024 && cfg.min_n_for(GGML_TYPE_Q6_K) == 4096,
              "(b) gate thresholds parsed before the probe");

        for (size_t i = 0; i < n; ++i) {
            const bool got = claims_matmul(dev, ctx, cases[i].type, cases[i].K, cases[i].N, cases[i].M);
            char label[192];
            std::snprintf(label, sizeof(label),
                          "%s: supports_op %d must equal the ungated answer %d",
                          cases[i].what, int(got), int(unset_answers[i]));
            check(got == unset_answers[i], label);
        }
    }
}

void test_gate_predicate(ggml_context * ctx) {
    std::fprintf(stderr, "[test] MIN_N=1024 gates the predicate, not supports_op\n");

    EnvGuard g({
        XDNA_GATE_ENV_UNSET,
        EnvVar{"GGML_XDNA_MODE", "accel"},
        EnvVar{"GGML_XDNA_MIN_N", "1024"},
    });

    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.min_n == 1024, "MIN_N=1024 parsed");
    check(cfg.min_n_for(GGML_TYPE_Q4_K) == 1024, "Q4_K inherits the global threshold");
    check(cfg.min_n_for(GGML_TYPE_Q6_K) == 1024, "Q6_K inherits the global threshold");

    static const Case cases[] = {
        { GGML_TYPE_Q4_K, 1536, 128,  512, true,  "(c) Q4_K N=128 gated" },
        { GGML_TYPE_Q4_K, 1536, 256,  512, true,  "(c) Q4_K N=256 gated" },
        { GGML_TYPE_Q4_K, 1536, 512,  512, true,  "(c) Q4_K N=512 gated" },
        { GGML_TYPE_Q4_K, 1536, 1023, 512, true,  "(c) Q4_K N=1023 gated (below boundary)" },
        { GGML_TYPE_Q4_K, 1536, 1024, 512, false, "(c) Q4_K N=1024 not gated (boundary)" },
        { GGML_TYPE_Q4_K, 1536, 1536, 512, false, "(c) Q4_K N=1536 not gated" },
        { GGML_TYPE_Q4_K, 1536, 8960, 512, false, "(c) Q4_K N=8960 not gated" },
        { GGML_TYPE_Q6_K, 1536, 512,  512, true,  "(c) Q6_K N=512 gated" },
        { GGML_TYPE_Q6_K, 1536, 1536, 512, false, "(c) Q6_K N=1536 not gated" },
        // N is src0->ne[1] (weight rows), not K = src0->ne[0].
        { GGML_TYPE_Q4_K, 8960, 256,  512, true,  "(c) K=8960 N=256 gated (N is ne[1])" },
        { GGML_TYPE_Q4_K, 256,  8960, 512, false, "(c) K=256 N=8960 not gated (N is ne[1])" },
        // The predicate is N-only; M does not affect it.
        { GGML_TYPE_Q4_K, 1536, 256,  1,   true,  "(c) N=256 gated even at M=1" },
    };
    run_gate_cases(ctx, cases, sizeof(cases) / sizeof(cases[0]));

    // Non-MUL_MAT ops and null input are never gated.
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 256);
        ggml_tensor * add = ggml_add(ctx, a, b);
        check(!xdna::mul_mat_n_below_gate(cfg, add), "(c) non-MUL_MAT op is never gated");
        check(!xdna::mul_mat_n_below_gate(cfg, nullptr), "(c) null op is never gated");

        ggml_tensor * w  = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, 1536, 64, 4);
        ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1536, 512, 4);
        ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 512, 4);
        ggml_tensor * mmid = ggml_mul_mat_id(ctx, w, x, id);
        check(!xdna::mul_mat_n_below_gate(cfg, mmid), "(c) MUL_MAT_ID is never gated");
    }
}

void test_per_type_override(ggml_context * ctx) {
    std::fprintf(stderr, "[test] per-quant override wins over the global threshold\n");

    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "1024"},
            EnvVar{"GGML_XDNA_MIN_N_Q6_K", "256"},
        });
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.min_n_for(GGML_TYPE_Q6_K) == 256, "(c) Q6_K override 256 parsed");
        check(cfg.min_n_for(GGML_TYPE_Q4_K) == 1024, "(c) Q4_K keeps the global 1024");

        static const Case cases[] = {
            { GGML_TYPE_Q6_K, 1536, 128,  512, true,  "(c) Q6_K N=128 gated by override 256" },
            { GGML_TYPE_Q6_K, 1536, 255,  512, true,  "(c) Q6_K N=255 gated by override 256" },
            { GGML_TYPE_Q6_K, 1536, 256,  512, false, "(c) Q6_K N=256 not gated by override 256" },
            { GGML_TYPE_Q6_K, 1536, 512,  512, false, "(c) Q6_K N=512 not gated by override 256" },
            { GGML_TYPE_Q4_K, 1536, 512,  512, true,  "(c) Q4_K N=512 gated by global 1024" },
            { GGML_TYPE_Q4_K, 1536, 1024, 512, false, "(c) Q4_K N=1024 not gated" },
        };
        run_gate_cases(ctx, cases, sizeof(cases) / sizeof(cases[0]));
    }

    // Override alone (global disabled) gates only that quant.
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N_Q6_K", "4096"},
        });
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.min_n == 0, "(c) global stays disabled");
        check(cfg.min_n_for(GGML_TYPE_Q6_K) == 4096, "(c) Q6_K-only threshold parsed");
        check(cfg.min_n_for(GGML_TYPE_Q4_K) == 0, "(c) Q4_K remains ungated");

        static const Case cases[] = {
            { GGML_TYPE_Q6_K, 1536, 1536, 512, true,  "(c) Q6_K N=1536 gated by 4096" },
            { GGML_TYPE_Q6_K, 1536, 8960, 512, false, "(c) Q6_K N=8960 not gated by 4096" },
            { GGML_TYPE_Q4_K, 1536, 256,  512, false, "(c) Q4_K N=256 ungated" },
        };
        run_gate_cases(ctx, cases, sizeof(cases) / sizeof(cases[0]));
    }

    // An explicit 0 override disables the gate for that quant even when the global is on.
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "1024"},
            EnvVar{"GGML_XDNA_MIN_N_Q6_K", "0"},
        });
        check(xdna::XdnaConfig::get().min_n_for(GGML_TYPE_Q6_K) == 0, "(c) Q6_K override 0 disables");

        static const Case cases[] = {
            { GGML_TYPE_Q6_K, 1536, 128, 512, false, "(c) Q6_K N=128 ungated by override 0" },
            { GGML_TYPE_Q4_K, 1536, 128, 512, true,  "(c) Q4_K N=128 still gated" },
        };
        run_gate_cases(ctx, cases, sizeof(cases) / sizeof(cases[0]));
    }

    // Q4_0 has a parsed override even though its T2 bundle is optional.
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "1024"},
            EnvVar{"GGML_XDNA_MIN_N_Q4_0", "128"},
        });
        check(xdna::XdnaConfig::get().min_n_for(GGML_TYPE_Q4_0) == 128, "(c) Q4_0 override parsed");

        static const Case cases[] = {
            { GGML_TYPE_Q4_0, 1536, 127, 512, true,  "(c) Q4_0 N=127 gated by override 128" },
            { GGML_TYPE_Q4_0, 1536, 128, 512, false, "(c) Q4_0 N=128 not gated by override 128" },
        };
        run_gate_cases(ctx, cases, sizeof(cases) / sizeof(cases[0]));
    }
}

void test_invalid_values_ignored(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] invalid gate values are ignored (warning at log level >= WARN)\n");

    static const char * bad_globals[] = { "abc", "1024junk", "-5", "2000000", "1.5" };
    for (const char * v : bad_globals) {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", v},
        });
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        if (cfg.min_n != 0 || cfg.min_n_override_count != 0) {
            std::fprintf(stderr, "    MIN_N='%s' unexpectedly parsed as %d\n", v, cfg.min_n);
        }
        check(cfg.min_n == 0, "(d) invalid MIN_N ignored (disabled)");
        check(claims_matmul(dev, ctx, GGML_TYPE_Q4_K, 1536, 256, 512),
              "(d) invalid MIN_N leaves the supports_op answer unchanged");
        check(!below_gate(ctx, GGML_TYPE_Q4_K, 1536, 256, 512),
              "(d) invalid MIN_N leaves the predicate off");
    }

    // Invalid override is dropped; the quant falls back to the valid global gate.
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "1024"},
            EnvVar{"GGML_XDNA_MIN_N_Q6_K", "oops"},
        });
        const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
        check(cfg.min_n == 1024, "(d) valid global kept next to an invalid override");
        check(cfg.min_n_override_count == 0, "(d) invalid override not stored");
        check(cfg.min_n_for(GGML_TYPE_Q6_K) == 1024, "(d) Q6_K falls back to the global gate");
        check(below_gate(ctx, GGML_TYPE_Q6_K, 1536, 512, 512),
              "(d) Q6_K N=512 gated by the global gate");
        check(!below_gate(ctx, GGML_TYPE_Q6_K, 1536, 1536, 512),
              "(d) Q6_K N=1536 not gated by the global gate");
    }

    // Explicit 0 is valid and means "disabled".
    {
        EnvGuard g({
            XDNA_GATE_ENV_UNSET,
            EnvVar{"GGML_XDNA_MODE", "accel"},
            EnvVar{"GGML_XDNA_MIN_N", "0"},
        });
        check(xdna::XdnaConfig::get().min_n == 0, "(d) MIN_N=0 accepted as disabled");
        check(!below_gate(ctx, GGML_TYPE_Q4_K, 1536, 256, 512),
              "(d) MIN_N=0 leaves the predicate off");
        check(claims_matmul(dev, ctx, GGML_TYPE_Q4_K, 1536, 256, 512),
              "(d) MIN_N=0 claims small N like the default");
    }
}

void test_igpu_untouched(ggml_backend_dev_t dev, ggml_context * ctx) {
    std::fprintf(stderr, "[test] IGPU admission never consults the gate\n");

    // Mode unset = IGPU. Small N must stay claimed regardless of MIN_N.
    EnvGuard g({
        XDNA_GATE_ENV_UNSET,
        EnvVar{"GGML_XDNA_MODE", nullptr},
        EnvVar{"GGML_XDNA_MIN_N", "1024"},
    });
    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(!cfg.accel_mode, "config reports IGPU mode");
    check(cfg.min_n == 1024, "MIN_N is parsed in IGPU mode too");

    static const Case cases[] = {
        { GGML_TYPE_Q4_K, 1536, 256,  512, true, "(e) IGPU Q4_K N=256 still accepted" },
        { GGML_TYPE_Q4_K, 1536, 512,  512, true, "(e) IGPU Q4_K N=512 still accepted" },
        { GGML_TYPE_Q6_K, 1536, 256,  512, true, "(e) IGPU Q6_K N=256 still accepted" },
        { GGML_TYPE_Q4_K, 1536, 1536, 512, true, "(e) IGPU Q4_K N=1536 still accepted" },
    };
    run_claim_cases(dev, ctx, cases, sizeof(cases) / sizeof(cases[0]));
}

// (f) End-to-end routing smoke test: a gated MUL_MAT is still claimed by supports_op and
// graph_compute must compute it without the NPU. The existing harness can run a graph with
// the HAX CPU fallback (no .xclbin, no XRT), so this exercises the route selection itself.
// The chosen NodeRoute is not visible from this test (the stats counters conflate the NPU
// CPU-fallback and the gated HAX path), so correctness plus the unchanged supports_op answer
// is what is asserted here.
void test_graph_routing_gated(ggml_backend_dev_t dev) {
    std::fprintf(stderr, "[test] graph_compute keeps a gated MUL_MAT on the HAX fallback\n");

    EnvGuard g({
        XDNA_GATE_ENV_UNSET,
        EnvVar{"GGML_XDNA_MODE", "accel"},
        EnvVar{"GGML_XDNA_MIN_N", "4096"},
    });

    const xdna::XdnaConfig & cfg = xdna::XdnaConfig::get();
    check(cfg.accel_mode, "(f) ACCEL mode active");
    check(cfg.min_n == 4096, "(f) gate threshold parsed");

    const int64_t K = 256;
    const int64_t N = 64; // below the gate
    const int64_t M = 64; // >= min_batch, so only the N gate can divert it

    ggml_context * ctx = make_ctx(16u * 1024u * 1024u);
    check(ctx != nullptr, "(f) context created");
    if (ctx == nullptr) {
        return;
    }

    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    check(xdna::mul_mat_n_below_gate(cfg, y), "(f) node is below the N gate");
    check(ggml_backend_dev_supports_op(dev, y),
          "(f) supports_op still claims the gated node (no Vulkan fall-through)");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    check(buft != nullptr, "(f) XDNA_Host buffer type");
    if (buft == nullptr) {
        ggml_free(ctx);
        return;
    }

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    check(buf != nullptr, "(f) XDNA_Host tensors allocated");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }

    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            wf[static_cast<size_t>(n * K + k)] =
                0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k));
        }
    }
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            xf[static_cast<size_t>(m * K + k)] =
                0.8f * std::cos(0.013f * static_cast<float>(k) + 0.37f * static_cast<float>(m));
        }
    }

    std::vector<ggml_fp16_t> w16(static_cast<size_t>(K) * static_cast<size_t>(N));
    ggml_fp32_to_fp16_row(wf.data(), w16.data(), static_cast<int64_t>(w16.size()));
    ggml_backend_tensor_set(w, w16.data(), 0, w16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    check(graph != nullptr, "(f) cgraph created");
    if (graph == nullptr) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }
    ggml_build_forward_expand(graph, y);

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "(f) XDNA backend initialised");
    if (backend == nullptr) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }

    const enum ggml_status st = ggml_backend_graph_compute(backend, graph);
    check(st == GGML_STATUS_SUCCESS, "(f) gated graph computes successfully on the HAX path");

    std::vector<float> got(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

    double err_sq = 0.0;
    double ref_sq = 0.0;
    bool   finite = true;
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref += static_cast<double>(ggml_fp16_to_fp32(w16[static_cast<size_t>(n * K + k)])) *
                       static_cast<double>(xf[static_cast<size_t>(m * K + k)]);
            }
            const float gv = got[static_cast<size_t>(m * N + n)];
            finite = finite && std::isfinite(gv);
            const double d = static_cast<double>(gv) - ref;
            err_sq += d * d;
            ref_sq += ref * ref;
        }
    }
    const double nmse = (ref_sq > 0.0) ? (err_sq / ref_sq) : err_sq;
    char label[192];
    std::snprintf(label, sizeof(label), "(f) gated output matches the CPU reference (nmse %.3e)", nmse);
    check(finite && nmse < 1e-6, label);

    ggml_backend_free(backend);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

} // namespace

int main() {
    ggml_backend_dev_t dev = xdna_dev0();
    if (dev == nullptr) {
        std::fprintf(stderr, "test_min_n_gate: no XDNA device registered; skipping\n");
        return 77; // CTest SKIP_RETURN_CODE
    }

    ggml_context * ctx = make_ctx();
    if (ctx == nullptr) {
        std::fprintf(stderr, "test_min_n_gate: ggml_init failed\n");
        return 1;
    }

    test_default_unchanged(dev, ctx);
    test_supports_op_ignores_gate(dev, ctx);
    test_gate_predicate(ctx);
    test_per_type_override(ctx);
    test_invalid_values_ignored(dev, ctx);
    test_igpu_untouched(dev, ctx);
    test_graph_routing_gated(dev);

    ggml_free(ctx);

    std::fprintf(stderr, "test_min_n_gate: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
