// ggml-xdna — Unit tests for the FP64 reference GEMM + Module 2 staging helpers
//
// Standalone binary (no XRT / no backend required): links only libggml-base.
// Exercises:
//   * xdna_pad_m / xdna_pad_n tile geometry
//   * xdna_f32_to_bf16_row (normals, ties-to-even, subnormals, -0.0, NaN, Inf)
//   * xdna_f16_to_bf16_row / xdna_bf16_to_f32_scalar
//   * xdna_stage_activations_bf16 over non-contiguous F32/F16/BF16 tensors + zero padding
//   * xdna_unstage_output_f32 into strided F32/BF16/F16 destinations
//   * xdna_group_mul_mat_id + gather/scatter roundtrip (incl. strided ids, broadcast src1)
//   * ref_mul_mat_fp64 over F16 / BF16 / Q4_K / Q6_K / Q8_0 / Q4_0
//   * Split numerical gates (M1/M2/M3): BF16 1e-5, F16->BF16 5e-5, Q4_K/Q6_K 3e-5 + cos
//   * ref_flash_attn_ext_fp64 causal / non-causal attention against a naive reference

#include "ref_gemm_fp64.hpp"
#include "xdna_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

using namespace xdna; // NOLINT(google-build-using-namespace): test binary, internal API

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

void expect_u16(const char * label, uint16_t got, uint16_t want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got 0x%04x want 0x%04x\n", label, got, want);
    }
}

void expect_size(const char * label, size_t got, size_t want) {
    ++g_checks;
    if (got != want) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %zu want %zu\n", label, got, want);
    }
}

void expect_near(const char * label, double got, double want, double tol) {
    ++g_checks;
    if (!(std::fabs(got - want) <= tol)) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s: got %.17g want %.17g (tol %.3g)\n", label, got, want, tol);
    }
}

// Independent IEEE-754 RNE float32 -> bfloat16 conversion used to build the
// expected values of the staging / MoE layout tests (the converter itself is
// pinned by the hard-coded table in test_f32_to_bf16()).
uint16_t bf16_bits_ref(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return 0x7fc0U;
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}

ggml_context * make_ctx(size_t bytes = 32u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

// Creates a metadata-only tensor with explicitly controlled strides and a
// caller-owned backing store (no ggml allocator involvement).
ggml_tensor * make_raw_tensor(
        ggml_context *          ctx,
        ggml_type               type,
        std::vector<uint8_t> &  storage,
        int64_t                 ne0,
        int64_t                 ne1,
        int64_t                 ne2,
        int64_t                 ne3,
        size_t                  nb0,
        size_t                  nb1,
        size_t                  nb2,
        size_t                  nb3,
        uint8_t                 fill = 0) {
    ggml_tensor * t = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);
    t->nb[0] = nb0;
    t->nb[1] = nb1;
    t->nb[2] = nb2;
    t->nb[3] = nb3;
    storage.assign(nb3 * static_cast<size_t>(ne3) + 256, fill);
    t->data = storage.data();
    return t;
}

void store_f32(std::vector<uint8_t> & storage, size_t offset, float v) {
    std::memcpy(storage.data() + offset, &v, sizeof(v));
}

float f32_from_bf16(uint16_t b) {
    return xdna_bf16_to_f32_scalar(b);
}

// ============================================================================
// 1. Tile geometry padding
// ============================================================================
void test_pad() {
    std::fprintf(stderr, "[test] tile padding\n");

    struct MCase { size_t in; size_t want; };
    const MCase m_cases[] = {
        {   0,   32 }, {   1,   32 }, {  16,   32 }, {  31,   32 }, {  32,   32 },
        {  33,   64 }, {  63,   64 }, {  64,   64 }, {  65,  128 }, { 127,  128 },
        { 128,  128 }, { 129,  192 }, { 200,  256 }, { 255,  256 }, { 256,  256 },
        { 257,  320 }, { 1000, 1024 },
    };
    for (const MCase & c : m_cases) {
        char label[96];
        std::snprintf(label, sizeof(label), "xdna_pad_m(%zu) == %zu", c.in, c.want);
        expect_size(label, xdna_pad_m(c.in), c.want);
    }

    const MCase n_cases[] = {
        {   0,  256 }, {   1,  256 }, { 255,  256 }, { 256,  256 },
        { 257,  512 }, { 511,  512 }, { 512,  512 }, { 1000, 1024 }, { 4096, 4096 },
    };
    for (const MCase & c : n_cases) {
        char label[96];
        std::snprintf(label, sizeof(label), "xdna_pad_n(%zu) == %zu", c.in, c.want);
        expect_size(label, xdna_pad_n(c.in), c.want);
    }
}

// ============================================================================
// 2. FP32 -> BF16 conversion
// ============================================================================
struct Bf16Case {
    uint32_t bits;
    uint16_t want;
    const char * what;
};

const Bf16Case k_bf16_cases[] = {
    // Exact normals
    { 0x00000000u, 0x0000u, "+0.0" },
    { 0x80000000u, 0x8000u, "-0.0" },
    { 0x3f800000u, 0x3f80u, "1.0" },
    { 0xbf800000u, 0xbf80u, "-1.0" },
    { 0x40000000u, 0x4000u, "2.0" },
    { 0xbfc00000u, 0xbfc0u, "-1.5" },
    { 0x40490fdbu, 0x4049u, "pi" },
    { 0x47800000u, 0x4780u, "65536.0" },
    // Ties-to-even
    { 0x3f808000u, 0x3f80u, "tie -> even (1.00390625)" },
    { 0x3f818000u, 0x3f82u, "tie -> even (low mantissa bit set)" },
    { 0x00008000u, 0x0000u, "subnormal tie -> even zero" },
    { 0x00018000u, 0x0002u, "subnormal tie -> even two" },
    // Subnormals (must NOT be flushed to zero)
    { 0x00010000u, 0x0001u, "2^-133 exact bf16 subnormal" },
    { 0x0000ffffu, 0x0001u, "just below 2^-133 rounds up" },
    { 0x00000001u, 0x0000u, "min f32 subnormal -> 0" },
    { 0x00020000u, 0x0002u, "2^-132" },
    { 0x00080000u, 0x0008u, "2^-130" },
    // NaNs canonicalised to positive quiet NaN
    { 0x7fc00000u, 0x7fc0u, "qNaN" },
    { 0x7f800001u, 0x7fc0u, "sNaN" },
    { 0xffc00000u, 0x7fc0u, "-qNaN -> +qNaN" },
    { 0x7fffffffu, 0x7fc0u, "max NaN payload" },
    // Infinities preserved
    { 0x7f800000u, 0x7f80u, "+Inf" },
    { 0xff800000u, 0xff80u, "-Inf" },
};

void test_f32_to_bf16() {
    std::fprintf(stderr, "[test] xdna_f32_to_bf16_row / xdna_f16_to_bf16_row\n");

    for (const Bf16Case & c : k_bf16_cases) {
        float f;
        std::memcpy(&f, &c.bits, sizeof(f));

        uint16_t got = 0xdead;
        xdna_f32_to_bf16_row(&f, &got, 1);
        char label[128];
        std::snprintf(label, sizeof(label), "f32->bf16 scalar 0x%08x (%s)", c.bits, c.what);
        expect_u16(label, got, c.want);
    }

    // Each special value must survive the SIMD fast path too: place it at
    // several positions inside a 64-element row of ordinary normals.
    for (const Bf16Case & c : k_bf16_cases) {
        for (int pos = 0; pos < 64; pos += 13) {
            float src[64];
            uint16_t got[64];
            for (int i = 0; i < 64; ++i) {
                src[i] = 0.375f * static_cast<float>(i) - 4.0f;
            }
            std::memcpy(&src[pos], &c.bits, sizeof(float));
            xdna_f32_to_bf16_row(src, got, 64);

            char label[160];
            std::snprintf(label, sizeof(label), "f32->bf16 vector pos %d 0x%08x (%s)", pos, c.bits, c.what);
            expect_u16(label, got[pos], c.want);
            // ... and the surrounding normals must still be exact.
            for (int i = 0; i < 64; ++i) {
                if (i == pos) {
                    continue;
                }
                if (got[i] != bf16_bits_ref(src[i])) {
                    char l2[160];
                    std::snprintf(l2, sizeof(l2), "f32->bf16 vector neighbour %d pos %d", i, pos);
                    expect(false, l2);
                    break;
                }
            }
        }
    }

    // All vector length classes: tail handling must agree with the scalar reference.
    for (size_t n : { 1u, 7u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 100u, 257u }) {
        std::vector<float>    src(n);
        std::vector<uint16_t> got(n, 0xbeef);
        for (size_t i = 0; i < n; ++i) {
            src[i] = std::sin(0.031f * static_cast<float>(i)) * 37.0f;
        }
        xdna_f32_to_bf16_row(src.data(), got.data(), n);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            bad += (got[i] != bf16_bits_ref(src[i])) ? 1 : 0;
        }
        char label[96];
        std::snprintf(label, sizeof(label), "f32->bf16 length %zu all match scalar RNE", n);
        expect(bad == 0, label);
    }

    // Randomized IEEE-754 bit patterns: the AVX-512 path (including its
    // special-value fallback routing) must agree with scalar RNE for normals,
    // subnormals, zeros, NaNs and infinities alike.
    {
        uint32_t state = 0x12345678u;
        auto next_bits = [&state]() {
            state = state * 1664525u + 1013904223u;
            return state;
        };
        const size_t n = 4096;
        std::vector<float>    src(n);
        std::vector<uint16_t> got(n, 0);
        std::vector<uint16_t> want(n, 0);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = next_bits();
            switch (i % 4u) {
                case 0:  u &= 0x807fffffu; break;                       // zeros / tiny normals / subnormals
                case 1:  u = (u & 0x807fffffu) | 0x7f800000u; break;    // NaN / +/-Inf
                case 2:  u &= 0x80ffffffu; break;                       // dense subnormal sweep
                default: break;                                         // unrestricted
            }
            std::memcpy(&src[i], &u, sizeof(u));
            want[i] = bf16_bits_ref(src[i]);
        }
        xdna_f32_to_bf16_row(src.data(), got.data(), n);
        size_t bad = 0;
        for (size_t i = 0; i < n; ++i) {
            bad += (got[i] != want[i]) ? 1 : 0;
        }
        expect(bad == 0, "f32->bf16 4096 randomized bit patterns match scalar RNE");
    }

    // Zero length must be a no-op.
    xdna_f32_to_bf16_row(nullptr, nullptr, 0);
    expect(true, "f32->bf16 null/zero length no-op");

    // BF16 -> FP32 widening.
    expect_near("bf16->f32 1.0", static_cast<double>(xdna_bf16_to_f32_scalar(0x3f80u)), 1.0, 0.0);
    expect_near("bf16->f32 -2.0", static_cast<double>(xdna_bf16_to_f32_scalar(0xc000u)), -2.0, 0.0);
    expect_near("bf16->f32 2^-133 subnormal",
                static_cast<double>(xdna_bf16_to_f32_scalar(0x0001u)), std::ldexp(1.0, -133), 0.0);
    {
        const float neg_zero = xdna_bf16_to_f32_scalar(0x8000u);
        expect(neg_zero == 0.0f && std::signbit(neg_zero), "bf16->f32 -0.0 keeps sign");
    }

    // F16 -> BF16: exact values only, so the result must be a plain truncation.
    struct F16Case { uint16_t f16; float exact; };
    const F16Case f16_cases[] = {
        { 0x3c00u,  1.0f },   // 1.0
        { 0xc100u, -2.5f },   // -2.5
        { 0x3800u,  0.5f },   // 0.5
        { 0x4200u,  3.0f },   // 3.0
        { 0x3400u,  0.25f },  // 0.25
        { 0x0000u,  0.0f },   // 0.0
        { 0x8000u, -0.0f },   // -0.0
        { 0xbc00u, -1.0f },   // -1.0
    };
    std::vector<ggml_fp16_t> f16_src;
    std::vector<float>       f16_exact;
    for (const F16Case & c : f16_cases) {
        f16_src.push_back(c.f16);
        f16_exact.push_back(c.exact);
    }
    std::vector<uint16_t> f16_got(f16_src.size(), 0xdead);
    xdna_f16_to_bf16_row(f16_src.data(), f16_got.data(), f16_src.size());
    for (size_t i = 0; i < f16_src.size(); ++i) {
        uint32_t ub;
        std::memcpy(&ub, &f16_exact[i], sizeof(ub));
        char label[96];
        std::snprintf(label, sizeof(label), "f16->bf16 exact value %zu", i);
        expect_u16(label, f16_got[i], static_cast<uint16_t>(ub >> 16));
    }

    // Longer F16 row exercises the chunked scratch path (n > 256).
    std::vector<ggml_fp16_t> f16_long(600);
    for (size_t i = 0; i < f16_long.size(); ++i) {
        f16_long[i] = ggml_fp32_to_fp16(static_cast<float>(i) * 0.25f);
    }
    std::vector<uint16_t> f16_long_got(f16_long.size(), 0);
    xdna_f16_to_bf16_row(f16_long.data(), f16_long_got.data(), f16_long.size());
    size_t bad = 0;
    for (size_t i = 0; i < f16_long.size(); ++i) {
        const float exact = ggml_fp16_to_fp32(f16_long[i]);
        bad += (f16_long_got[i] != bf16_bits_ref(exact)) ? 1 : 0;
    }
    expect(bad == 0, "f16->bf16 long chunked row");
}

// ============================================================================
// 3. Activation staging
// ============================================================================
void test_staging_f32() {
    std::fprintf(stderr, "[test] xdna_stage_activations_bf16 (F32, strided)\n");

    const int64_t K        = 256;
    const int64_t M_real   = 40;
    const int64_t M_padded = static_cast<int64_t>(xdna_pad_m(static_cast<size_t>(M_real)));
    expect_size("pad_m(40) == 64", static_cast<size_t>(M_padded), 64u);

    const size_t nb0 = 4;
    const size_t nb1 = 4 * static_cast<size_t>(K) + 96;   // deliberately unaligned row pitch
    const size_t nb2 = nb1 * static_cast<size_t>(M_real) + 128;
    const size_t nb3 = nb2 * 2 + 192;

    ggml_context * ctx = make_ctx();
    std::vector<uint8_t> storage;
    ggml_tensor * src1 = make_raw_tensor(ctx, GGML_TYPE_F32, storage, K, M_real, 2, 2, nb0, nb1, nb2, nb3, 0xCD);

    auto value = [](int64_t k, int64_t m, int64_t b0, int64_t b1) {
        return 0.125f * static_cast<float>((k * 3 + m * 17 + b0 * 101 + b1 * 211) % 2001 - 1000);
    };
    for (int64_t b1 = 0; b1 < 2; ++b1) {
        for (int64_t b0 = 0; b0 < 2; ++b0) {
            for (int64_t m = 0; m < M_real; ++m) {
                for (int64_t k = 0; k < K; ++k) {
                    store_f32(storage,
                              static_cast<size_t>(b1) * nb3 + static_cast<size_t>(b0) * nb2 +
                                  static_cast<size_t>(m) * nb1 + static_cast<size_t>(k) * nb0,
                              value(k, m, b0, b1));
                }
            }
        }
    }

    std::vector<uint16_t> dst(static_cast<size_t>(M_padded) * static_cast<size_t>(K), 0xabcd);
    for (int64_t b1 = 0; b1 < 2; ++b1) {
        for (int64_t b0 = 0; b0 < 2; ++b0) {
            std::fill(dst.begin(), dst.end(), 0xabcdu);
            xdna_stage_activations_bf16(src1, dst.data(), K, M_real, M_padded, b0, b1);

            size_t bad_payload = 0;
            for (int64_t m = 0; m < M_real; ++m) {
                for (int64_t k = 0; k < K; ++k) {
                    const uint16_t want = bf16_bits_ref(value(k, m, b0, b1));
                    bad_payload += (dst[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] != want) ? 1 : 0;
                }
            }
            char label[128];
            std::snprintf(label, sizeof(label), "stage F32 batch (%lld,%lld) payload", (long long) b0, (long long) b1);
            expect(bad_payload == 0, label);

            size_t bad_tail = 0;
            for (int64_t m = M_real; m < M_padded; ++m) {
                for (int64_t k = 0; k < K; ++k) {
                    bad_tail += (dst[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] != 0) ? 1 : 0;
                }
            }
            std::snprintf(label, sizeof(label), "stage F32 batch (%lld,%lld) zero tail rows", (long long) b0, (long long) b1);
            expect(bad_tail == 0, label);
        }
    }

    // Interleaved F32 element stride (nb[0] == 8) must take the gather path.
    {
        const size_t inb0 = 8;
        const size_t inb1 = inb0 * static_cast<size_t>(K) + 40;
        const size_t inb2 = inb1 * static_cast<size_t>(M_real);
        const size_t inb3 = inb2;
        std::vector<uint8_t> st2;
        ggml_tensor * t2 = make_raw_tensor(ctx, GGML_TYPE_F32, st2, K, M_real, 1, 1, inb0, inb1, inb2, inb3, 0);
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                store_f32(st2, static_cast<size_t>(m) * inb1 + static_cast<size_t>(k) * inb0,
                          static_cast<float>(k) - static_cast<float>(m));
            }
        }
        std::fill(dst.begin(), dst.end(), 0x1234u);
        xdna_stage_activations_bf16(t2, dst.data(), K, M_real, M_padded, 0, 0);
        size_t bad = 0;
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                const float v = static_cast<float>(k) - static_cast<float>(m);
                bad += (dst[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] != bf16_bits_ref(v)) ? 1 : 0;
            }
        }
        expect(bad == 0, "stage F32 interleaved nb[0]==8");
    }

    // M_real == 0: everything must be zeroed.
    {
        std::fill(dst.begin(), dst.end(), 0x7777u);
        xdna_stage_activations_bf16(src1, dst.data(), K, 0, M_padded, 0, 0);
        const bool all_zero = std::all_of(dst.begin(), dst.end(), [](uint16_t v) { return v == 0; });
        expect(all_zero, "stage M_real==0 zero-fills all padded rows");
    }

    ggml_free(ctx);
}

void test_staging_bf16_f16() {
    std::fprintf(stderr, "[test] xdna_stage_activations_bf16 (BF16 / F16, strided)\n");

    const int64_t K        = 128;
    const int64_t M_real   = 20;
    const int64_t M_padded = static_cast<int64_t>(xdna_pad_m(static_cast<size_t>(M_real)));
    const size_t  nb1      = 2 * static_cast<size_t>(K) + 32;
    const size_t  nb2      = nb1 * static_cast<size_t>(M_real) + 16;

    ggml_context * ctx = make_ctx();
    std::vector<uint16_t> dst(static_cast<size_t>(M_padded) * static_cast<size_t>(K), 0x5555u);

    // --- BF16 source: bit-exact copy including NaN payload patterns.
    {
        std::vector<uint8_t> storage;
        ggml_tensor * t = make_raw_tensor(ctx, GGML_TYPE_BF16, storage, K, M_real, 2, 1, 2, nb1, nb2, nb2 * 2, 0);
        auto val = [](int64_t k, int64_t m, int64_t b0) {
            return static_cast<uint16_t>((k * 37 + m * 101 + b0 * 4099 + 0x3c00) & 0xffff);
        };
        for (int64_t b0 = 0; b0 < 2; ++b0) {
            for (int64_t m = 0; m < M_real; ++m) {
                for (int64_t k = 0; k < K; ++k) {
                    const uint16_t v = val(k, m, b0);
                    std::memcpy(storage.data() + static_cast<size_t>(b0) * nb2 + static_cast<size_t>(m) * nb1 + static_cast<size_t>(k) * 2, &v, 2);
                }
            }
        }
        for (int64_t b0 = 0; b0 < 2; ++b0) {
            std::fill(dst.begin(), dst.end(), 0x5555u);
            xdna_stage_activations_bf16(t, dst.data(), K, M_real, M_padded, b0, 0);
            size_t bad = 0;
            for (int64_t m = 0; m < M_real; ++m) {
                for (int64_t k = 0; k < K; ++k) {
                    bad += (dst[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] != val(k, m, b0)) ? 1 : 0;
                }
            }
            char label[96];
            std::snprintf(label, sizeof(label), "stage BF16 bit-exact (batch %lld)", (long long) b0);
            expect(bad == 0, label);
        }
        const bool tail_zero = std::all_of(
            dst.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(M_real) * static_cast<size_t>(K)),
            dst.end(), [](uint16_t v) { return v == 0; });
        expect(tail_zero, "stage BF16 zero tail rows");
    }

    // --- F16 source with exactly representable values.
    {
        std::vector<uint8_t> storage;
        ggml_tensor * t = make_raw_tensor(ctx, GGML_TYPE_F16, storage, K, M_real, 1, 1, 2, nb1, nb2, nb2, 0);
        auto val_f16 = [](int64_t k, int64_t m) {
            return ggml_fp32_to_fp16(static_cast<float>((k % 13) - 6) * 0.25f + static_cast<float>(m) * 0.5f);
        };
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                const ggml_fp16_t v = val_f16(k, m);
                std::memcpy(storage.data() + static_cast<size_t>(m) * nb1 + static_cast<size_t>(k) * 2, &v, 2);
            }
        }
        std::fill(dst.begin(), dst.end(), 0x5555u);
        xdna_stage_activations_bf16(t, dst.data(), K, M_real, M_padded, 0, 0);
        size_t bad = 0;
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                const float exact = ggml_fp16_to_fp32(val_f16(k, m));
                bad += (dst[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] != bf16_bits_ref(exact)) ? 1 : 0;
            }
        }
        expect(bad == 0, "stage F16 exact values");
    }

    ggml_free(ctx);
}

// ============================================================================
// 4. Output unstaging
// ============================================================================
void test_unstage() {
    std::fprintf(stderr, "[test] xdna_unstage_output_f32\n");

    const int64_t N_real   = 100;
    const int64_t N_padded = static_cast<int64_t>(xdna_pad_n(static_cast<size_t>(N_real))); // 256
    const int64_t M_real   = 33;
    expect_size("pad_n(100) == 256", static_cast<size_t>(N_padded), 256u);

    std::vector<float> src(static_cast<size_t>(M_real) * static_cast<size_t>(N_padded));
    for (int64_t m = 0; m < M_real; ++m) {
        for (int64_t n = 0; n < N_padded; ++n) {
            src[static_cast<size_t>(m) * static_cast<size_t>(N_padded) + static_cast<size_t>(n)] =
                0.25f * static_cast<float>(m * 7 - n * 3 + 1000);
        }
    }

    ggml_context * ctx = make_ctx();

    const size_t nb1 = 4 * static_cast<size_t>(N_real) + 40; // unaligned row pitch
    const size_t nb2 = nb1 * static_cast<size_t>(M_real) + 64;
    const size_t nb3 = nb2 * 2 + 80;

    std::vector<uint8_t> storage;
    ggml_tensor * dst = make_raw_tensor(ctx, GGML_TYPE_F32, storage, N_real, M_real, 2, 2, 4, nb1, nb2, nb3, 0xCD);

    xdna_unstage_output_f32(src.data(), dst, N_real, N_padded, M_real, /*b0=*/0, /*b1=*/1);

    const char * base = reinterpret_cast<const char *>(dst->data) + nb3; // batch (0,1)
    size_t bad = 0;
    for (int64_t m = 0; m < M_real; ++m) {
        for (int64_t n = 0; n < N_real; ++n) {
            float got = 0.0f;
            std::memcpy(&got, base + static_cast<size_t>(m) * nb1 + static_cast<size_t>(n) * 4, sizeof(got));
            const float want = src[static_cast<size_t>(m) * static_cast<size_t>(N_padded) + static_cast<size_t>(n)];
            bad += (got != want) ? 1 : 0;
        }
    }
    expect(bad == 0, "unstage F32 strided dst payload");

    // Row padding of the destination must be left untouched.
    size_t bad_pad = 0;
    for (int64_t m = 0; m < M_real; ++m) {
        const uint8_t * pad = reinterpret_cast<const uint8_t *>(base) + static_cast<size_t>(m) * nb1 + static_cast<size_t>(N_real) * 4;
        for (size_t j = 0; j < 16; ++j) {
            bad_pad += (pad[j] == 0xCD) ? 0 : 1;
        }
    }
    expect(bad_pad == 0, "unstage F32 leaves dst row padding untouched");

    // Untouched batch slice (1,1) must remain 0xCD.
    {
        const uint8_t * other = reinterpret_cast<const uint8_t *>(dst->data) + nb2 + nb3;
        size_t bad_other = 0;
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t n = 0; n < N_real; ++n) {
                bad_other += (other[static_cast<size_t>(m) * nb1 + static_cast<size_t>(n) * 4] == 0xCD) ? 0 : 1;
            }
        }
        expect(bad_other == 0, "unstage F32 leaves other batch slices untouched");
    }

    // BF16 destination (defensive path).
    {
        std::vector<uint8_t> st16;
        ggml_tensor * db = make_raw_tensor(ctx, GGML_TYPE_BF16, st16, N_real, M_real, 1, 1, 2, 2 * static_cast<size_t>(N_real), 2 * static_cast<size_t>(N_real) * static_cast<size_t>(M_real), 2 * static_cast<size_t>(N_real) * static_cast<size_t>(M_real), 0);
        xdna_unstage_output_f32(src.data(), db, N_real, N_padded, M_real, 0, 0);
        size_t bad16 = 0;
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t n = 0; n < N_real; ++n) {
                uint16_t got = 0;
                std::memcpy(&got, static_cast<const char *>(db->data) + static_cast<size_t>(m) * db->nb[1] + static_cast<size_t>(n) * 2, 2);
                const float want = src[static_cast<size_t>(m) * static_cast<size_t>(N_padded) + static_cast<size_t>(n)];
                bad16 += (got != bf16_bits_ref(want)) ? 1 : 0;
            }
        }
        expect(bad16 == 0, "unstage BF16 dst");
    }

    // F16 destination (defensive path).
    {
        std::vector<uint8_t> st16;
        ggml_tensor * dh = make_raw_tensor(ctx, GGML_TYPE_F16, st16, N_real, M_real, 1, 1, 2, 2 * static_cast<size_t>(N_real), 2 * static_cast<size_t>(N_real) * static_cast<size_t>(M_real), 2 * static_cast<size_t>(N_real) * static_cast<size_t>(M_real), 0);
        xdna_unstage_output_f32(src.data(), dh, N_real, N_padded, M_real, 0, 0);
        size_t bad16 = 0;
        for (int64_t m = 0; m < M_real; ++m) {
            for (int64_t n = 0; n < N_real; ++n) {
                ggml_fp16_t got = 0;
                std::memcpy(&got, static_cast<const char *>(dh->data) + static_cast<size_t>(m) * dh->nb[1] + static_cast<size_t>(n) * 2, 2);
                const float want = src[static_cast<size_t>(m) * static_cast<size_t>(N_padded) + static_cast<size_t>(n)];
                bad16 += (got != ggml_fp32_to_fp16(want)) ? 1 : 0;
            }
        }
        expect(bad16 == 0, "unstage F16 dst");
    }

    ggml_free(ctx);
}

// ============================================================================
// 5. MoE MUL_MAT_ID grouping + gather/scatter
// ============================================================================
void test_moe() {
    std::fprintf(stderr, "[test] xdna_group_mul_mat_id + gather/scatter\n");

    const int32_t n_expert      = 4;
    const int32_t n_expert_used = 2;
    const int64_t n_tokens      = 5;
    const int64_t K             = 32;
    const int64_t N             = 48;

    // ids[t][e]:  t=0 -> {0,1}, t=1 -> {1,2}, t=2 -> {2,3}, t=3 -> {3,0}, t=4 -> {1,3}
    const int32_t ids_vals[5][2] = {
        { 0, 1 }, { 1, 2 }, { 2, 3 }, { 3, 0 }, { 1, 3 },
    };

    ggml_context * ctx = make_ctx();

    // Build ids with a padded element stride (nb[0] == 8) to prove stride support.
    const size_t id_nb0 = 8;
    const size_t id_nb1 = id_nb0 * 2 + 16;
    std::vector<uint8_t> id_store;
    ggml_tensor * ids = make_raw_tensor(ctx, GGML_TYPE_I32, id_store, n_expert_used, n_tokens, 1, 1,
                                        id_nb0, id_nb1, id_nb1 * n_tokens, id_nb1 * n_tokens, 0xEE);
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_expert_used; ++e) {
            std::memcpy(id_store.data() + static_cast<size_t>(e) * id_nb0 + static_cast<size_t>(t) * id_nb1,
                        &ids_vals[t][e], sizeof(int32_t));
        }
    }

    std::vector<xdna::XdnaExpertGroup> groups = xdna::xdna_group_mul_mat_id(ids, n_expert);
    expect_size("moe group count", groups.size(), 4u);

    struct Expected { int32_t expert; int32_t n; int32_t token[4]; int32_t slot[4]; };
    const Expected expected[4] = {
        { 0, 2, { 0, 3, 0, 0 }, { 0, 1, 0, 0 } },
        { 1, 3, { 0, 1, 4, 0 }, { 1, 0, 0, 0 } },
        { 2, 2, { 1, 2, 0, 0 }, { 1, 0, 0, 0 } },
        { 3, 3, { 2, 3, 4, 0 }, { 1, 0, 1, 0 } },
    };

    for (size_t g = 0; g < groups.size() && g < 4; ++g) {
        char label[96];
        std::snprintf(label, sizeof(label), "moe group %zu expert id", g);
        expect(groups[g].expert_id == expected[g].expert, label);
        std::snprintf(label, sizeof(label), "moe group %zu assignment count", g);
        expect_size(label, groups[g].assignments.size(), static_cast<size_t>(expected[g].n));
        for (int i = 0; i < expected[g].n; ++i) {
            std::snprintf(label, sizeof(label), "moe group %zu assignment %d token", g, i);
            expect(groups[g].assignments[static_cast<size_t>(i)].token_col == expected[g].token[i], label);
            std::snprintf(label, sizeof(label), "moe group %zu assignment %d slot", g, i);
            expect(groups[g].assignments[static_cast<size_t>(i)].slot_idx == expected[g].slot[i], label);
        }
    }

    // --- gather: strided src1 [K, n_expert_used, n_tokens]
    const size_t s_nb1 = 4 * static_cast<size_t>(K) + 24;
    const size_t s_nb2 = s_nb1 * static_cast<size_t>(n_expert_used) + 8;
    std::vector<uint8_t> src_store;
    ggml_tensor * src1 = make_raw_tensor(ctx, GGML_TYPE_F32, src_store, K, n_expert_used, n_tokens, 1,
                                         4, s_nb1, s_nb2, s_nb2 * static_cast<size_t>(n_tokens), 0xCD);
    auto act = [](int64_t k, int64_t slot, int64_t token) {
        return 0.25f * static_cast<float>(k + 100 * slot + 1000 * token) - 17.0f;
    };
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t e = 0; e < n_expert_used; ++e) {
            for (int64_t k = 0; k < K; ++k) {
                store_f32(src_store,
                          static_cast<size_t>(k) * 4 + static_cast<size_t>(e) * s_nb1 + static_cast<size_t>(t) * s_nb2,
                          act(k, e, t));
            }
        }
    }

    std::vector<std::vector<uint16_t>> gathered(groups.size());
    for (size_t g = 0; g < groups.size(); ++g) {
        const int64_t M_padded = static_cast<int64_t>(xdna_pad_m(groups[g].assignments.size()));
        gathered[g].assign(static_cast<size_t>(M_padded) * static_cast<size_t>(K), 0xBEEFu);
        xdna::xdna_gather_expert_activations_bf16(src1, groups[g], gathered[g].data(), K, M_padded);

        size_t bad = 0;
        for (size_t i = 0; i < groups[g].assignments.size(); ++i) {
            const auto & a = groups[g].assignments[i];
            for (int64_t k = 0; k < K; ++k) {
                const uint16_t want = bf16_bits_ref(act(k, a.slot_idx, a.token_col));
                bad += (gathered[g][i * static_cast<size_t>(K) + static_cast<size_t>(k)] != want) ? 1 : 0;
            }
        }
        char label[112];
        std::snprintf(label, sizeof(label), "moe gather group %zu payload", g);
        expect(bad == 0, label);

        const bool tail_zero = std::all_of(
            gathered[g].begin() + static_cast<ptrdiff_t>(groups[g].assignments.size() * static_cast<size_t>(K)),
            gathered[g].end(), [](uint16_t v) { return v == 0; });
        std::snprintf(label, sizeof(label), "moe gather group %zu zero tail", g);
        expect(tail_zero, label);
    }

    // --- scatter each group's rows into dst, then verify total coverage.
    const size_t d_nb1 = 4 * static_cast<size_t>(N) + 32;
    const size_t d_nb2 = d_nb1 * static_cast<size_t>(n_expert_used) + 16;
    std::vector<uint8_t> dst_store;
    ggml_tensor * dst = make_raw_tensor(ctx, GGML_TYPE_F32, dst_store, N, n_expert_used, n_tokens, 1,
                                        4, d_nb1, d_nb2, d_nb2 * static_cast<size_t>(n_tokens), 0);
    // Poison with NaN so unwritten slots are detected.
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t e = 0; e < n_expert_used; ++e) {
                for (int64_t n = 0; n < N; ++n) {
                    store_f32(dst_store,
                              static_cast<size_t>(n) * 4 + static_cast<size_t>(e) * d_nb1 + static_cast<size_t>(t) * d_nb2,
                              nan);
                }
            }
        }
    }

    const int64_t N_padded = static_cast<int64_t>(xdna_pad_n(static_cast<size_t>(N)));
    for (size_t g = 0; g < groups.size(); ++g) {
        // Row i holds a signature: value = 1000*i + n, so we can verify mapping.
        std::vector<float> rows(static_cast<size_t>(N_padded) * static_cast<size_t>(N_padded), 0.0f);
        const size_t rows_stride = static_cast<size_t>(N_padded);
        for (size_t i = 0; i < groups[g].assignments.size(); ++i) {
            for (int64_t n = 0; n < N_padded; ++n) {
                rows[i * rows_stride + static_cast<size_t>(n)] = static_cast<float>(1000.0 * static_cast<double>(i) + static_cast<double>(n));
            }
        }
        xdna::xdna_scatter_expert_output_f32(rows.data(), dst, groups[g], N, N_padded);
    }

    size_t bad_scatter = 0;
    for (size_t g = 0; g < groups.size(); ++g) {
        for (size_t i = 0; i < groups[g].assignments.size(); ++i) {
            const auto & a = groups[g].assignments[i];
            for (int64_t n = 0; n < N; ++n) {
                float got = 0.0f;
                std::memcpy(&got,
                            static_cast<const char *>(dst->data) + static_cast<size_t>(a.slot_idx) * d_nb1 +
                                static_cast<size_t>(a.token_col) * d_nb2 + static_cast<size_t>(n) * 4,
                            sizeof(got));
                const float want = static_cast<float>(1000.0 * static_cast<double>(i) + static_cast<double>(n));
                bad_scatter += (got == want) ? 0 : 1;
            }
        }
    }
    expect(bad_scatter == 0, "moe scatter maps every (slot, token) to the right row");

    // --- gather -> scatter roundtrip reproduces the BF16-rounded activations.
    {
        std::vector<uint8_t> rt_store;
        ggml_tensor * rt = make_raw_tensor(ctx, GGML_TYPE_F32, rt_store, N, n_expert_used, n_tokens, 1,
                                           4, d_nb1, d_nb2, d_nb2 * static_cast<size_t>(n_tokens), 0xCD);
        for (size_t g = 0; g < groups.size(); ++g) {
            const size_t rows_stride = static_cast<size_t>(N_padded);
            std::vector<float> rows(static_cast<size_t>(N_padded) * rows_stride, 0.0f);
            for (size_t i = 0; i < groups[g].assignments.size(); ++i) {
                for (int64_t k = 0; k < K && k < N; ++k) {
                    rows[i * rows_stride + static_cast<size_t>(k)] = f32_from_bf16(gathered[g][i * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                }
            }
            xdna::xdna_scatter_expert_output_f32(rows.data(), rt, groups[g], N, N_padded);
        }

        size_t bad_rt = 0;
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t e = 0; e < n_expert_used; ++e) {
                for (int64_t k = 0; k < K && k < N; ++k) {
                    const int32_t expert = ids_vals[t][e];
                    // locate assignment row inside its group
                    size_t row = 0;
                    bool found = false;
                    for (size_t g = 0; g < groups.size(); ++g) {
                        if (groups[g].expert_id != expert) {
                            continue;
                        }
                        for (size_t i = 0; i < groups[g].assignments.size(); ++i) {
                            if (groups[g].assignments[i].token_col == t && groups[g].assignments[i].slot_idx == e) {
                                row   = i;
                                found = true;
                                break;
                            }
                        }
                    }
                    if (!found) {
                        ++bad_rt;
                        continue;
                    }
                    float got = 0.0f;
                    std::memcpy(&got,
                                static_cast<const char *>(rt->data) + static_cast<size_t>(e) * d_nb1 +
                                    static_cast<size_t>(t) * d_nb2 + static_cast<size_t>(k) * 4,
                                sizeof(got));
                    const float want = f32_from_bf16(bf16_bits_ref(act(k, e, t)));
                    (void) row;
                    bad_rt += (got == want) ? 0 : 1;
                }
            }
        }
        expect(bad_rt == 0, "moe gather->scatter roundtrip reproduces BF16 activations");
    }

    // --- src1 with ne[1] == 1 is broadcast across expert slots (slot % 1 == 0).
    {
        const size_t b_nb1 = 4 * static_cast<size_t>(K);
        const size_t b_nb2 = b_nb1 + 16;
        std::vector<uint8_t> b_store;
        ggml_tensor * b = make_raw_tensor(ctx, GGML_TYPE_F32, b_store, K, 1, n_tokens, 1,
                                          4, b_nb1, b_nb2, b_nb2 * static_cast<size_t>(n_tokens), 0);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < K; ++k) {
                store_f32(b_store, static_cast<size_t>(k) * 4 + static_cast<size_t>(t) * b_nb2, act(k, 0, t));
            }
        }
        std::vector<uint16_t> rows(static_cast<size_t>(xdna_pad_m(groups[1].assignments.size())) * static_cast<size_t>(K), 0);
        xdna::xdna_gather_expert_activations_bf16(b, groups[1], rows.data(), K, static_cast<int64_t>(rows.size() / K));
        size_t bad = 0;
        for (size_t i = 0; i < groups[1].assignments.size(); ++i) {
            const auto & a = groups[1].assignments[i];
            for (int64_t k = 0; k < K; ++k) {
                bad += (rows[i * static_cast<size_t>(K) + static_cast<size_t>(k)] != bf16_bits_ref(act(k, 0, a.token_col))) ? 1 : 0;
            }
        }
        expect(bad == 0, "moe gather broadcasts src1 with ne[1]==1");
    }

    // --- empty groups / degenerate inputs
    {
        std::vector<xdna::XdnaExpertGroup> none = xdna::xdna_group_mul_mat_id(nullptr, 4);
        expect(none.empty(), "moe grouping null ids -> empty");
        none = xdna::xdna_group_mul_mat_id(ids, 0);
        expect(none.empty(), "moe grouping zero experts -> empty");
        xdna::XdnaExpertGroup empty;
        empty.expert_id = 3;
        std::vector<uint16_t> rows(static_cast<size_t>(K), 0xFFFFu);
        xdna::xdna_gather_expert_activations_bf16(src1, empty, rows.data(), K, 1);
        expect(rows[0] == 0, "moe gather empty group zero-fills");
    }

    ggml_free(ctx);
}

// ============================================================================
// 6. FP64 reference GEMM across dtypes
// ============================================================================

// Independent naive reference used to cross-check ref_mul_mat_fp64: dequantizes
// weights via the canonical ggml trait and accumulates in long double.
void naive_mul_mat(const ggml_tensor * src0, const ggml_tensor * src1, std::vector<double> & out, bool bf16_sim) {
    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    out.assign(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0);

    std::vector<float> wrow(static_cast<size_t>(K));
    std::vector<float> arow(static_cast<size_t>(K));

    const ggml_type_traits * wtt = ggml_get_type_traits(src0->type);
    const ggml_type_traits * att = ggml_get_type_traits(src1->type);

    for (int64_t n = 0; n < N; ++n) {
        const char * wp = static_cast<const char *>(src0->data) + static_cast<size_t>(n) * src0->nb[1];
        if (src0->type == GGML_TYPE_F32) {
            std::memcpy(wrow.data(), wp, static_cast<size_t>(K) * sizeof(float));
        } else {
            wtt->to_float(wp, wrow.data(), K);
        }
        for (int64_t m = 0; m < M; ++m) {
            const char * ap = static_cast<const char *>(src1->data) + static_cast<size_t>(m) * src1->nb[1];
            if (src1->type == GGML_TYPE_F32) {
                for (int64_t k = 0; k < K; ++k) {
                    std::memcpy(&arow[static_cast<size_t>(k)], ap + static_cast<size_t>(k) * src1->nb[0], sizeof(float));
                }
            } else {
                att->to_float(ap, arow.data(), K);
            }
            long double acc = 0.0L;
            for (int64_t k = 0; k < K; ++k) {
                const float a = bf16_sim ? xdna_test::bf16_round(arow[static_cast<size_t>(k)])
                                         : arow[static_cast<size_t>(k)];
                acc += static_cast<long double>(wrow[static_cast<size_t>(k)]) * static_cast<long double>(a);
            }
            out[static_cast<size_t>(n) + static_cast<size_t>(m) * static_cast<size_t>(N)] = static_cast<double>(acc);
        }
    }
}

void test_ref_mul_mat() {
    std::fprintf(stderr, "[test] ref_mul_mat_fp64 (F16 / BF16 / Q4_K / Q6_K / Q8_0 / Q4_0)\n");

    const ggml_type types[] = {
        GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,
    };

    const int64_t K = 256;
    const int64_t N = 48;
    const int64_t M = 8;

    ggml_context * ctx = make_ctx();

    for (ggml_type type : types) {
        const char * tname = ggml_type_name(type);

        // Realistic weights + activations.
        std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                wf[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k)) +
                    0.01f * static_cast<float>((k * 7 + n * 13) % 11 - 5);
            }
        }

        std::vector<uint8_t> qbytes(ggml_row_size(type, K) * static_cast<size_t>(N));
        const size_t qsize = ggml_quantize_chunk(type, wf.data(), qbytes.data(), 0, N, K, nullptr);
        expect(qsize == qbytes.size(), "quantize_chunk size");

        std::vector<uint8_t> w_store = qbytes; // own the storage
        ggml_tensor * src0 = ggml_new_tensor_2d(ctx, type, K, N);
        src0->nb[0] = ggml_type_size(type);
        src0->nb[1] = ggml_row_size(type, K);
        src0->nb[2] = src0->nb[1] * static_cast<size_t>(N);
        src0->nb[3] = src0->nb[2];
        src0->data  = w_store.data();

        std::vector<float> af(static_cast<size_t>(K) * static_cast<size_t>(M));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                af[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::cos(0.013f * static_cast<float>(k) + 0.37f * static_cast<float>(m));
            }
        }

        // --- contiguous F32 activations
        ggml_tensor * src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        src1->data = af.data();

        std::vector<double> ref;
        const bool ok = xdna_test::ref_mul_mat_fp64(src0, src1, ref, false);
        char label[128];
        std::snprintf(label, sizeof(label), "%s ref_mul_mat_fp64 succeeds", tname);
        expect(ok, label);
        std::snprintf(label, sizeof(label), "%s ref_mul_mat_fp64 output size", tname);
        expect_size(label, ref.size(), static_cast<size_t>(N) * static_cast<size_t>(M));

        std::vector<double> naive;
        naive_mul_mat(src0, src1, naive, false);
        const xdna_test::ErrorMetrics m = xdna_test::compute_error_metrics(naive, ref);
        std::snprintf(label, sizeof(label), "%s ref vs naive long-double GEMM (nmse=%.3e)", tname, m.nmse);
        expect(m.nmse < 1e-30 && m.max_abs <= 1e-12, label);

        // --- non-contiguous activations (padded row pitch)
        const size_t a_nb1 = 4 * static_cast<size_t>(K) + 64;
        std::vector<uint8_t> a_store(a_nb1 * static_cast<size_t>(M) + 64, 0);
        for (int64_t m = 0; m < M; ++m) {
            std::memcpy(a_store.data() + static_cast<size_t>(m) * a_nb1, af.data() + static_cast<size_t>(m) * static_cast<size_t>(K),
                        static_cast<size_t>(K) * sizeof(float));
        }
        ggml_tensor * src1_strided = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        src1_strided->nb[0] = 4;
        src1_strided->nb[1] = a_nb1;
        src1_strided->nb[2] = a_nb1 * static_cast<size_t>(M);
        src1_strided->nb[3] = src1_strided->nb[2];
        src1_strided->data  = a_store.data();

        std::vector<double> ref_strided;
        std::snprintf(label, sizeof(label), "%s ref_mul_mat_fp64 strided src1 succeeds", tname);
        expect(xdna_test::ref_mul_mat_fp64(src0, src1_strided, ref_strided, false), label);
        const xdna_test::ErrorMetrics ms = xdna_test::compute_error_metrics(ref, ref_strided);
        std::snprintf(label, sizeof(label), "%s strided src1 matches", tname);
        expect(ms.nmse == 0.0 && ms.max_abs == 0.0, label);

        // --- BF16-simulated activations
        std::vector<double> ref_bf16;
        std::snprintf(label, sizeof(label), "%s ref_mul_mat_fp64 bf16-sim succeeds", tname);
        expect(xdna_test::ref_mul_mat_fp64(src0, src1, ref_bf16, true), label);
        std::vector<double> naive_bf16;
        naive_mul_mat(src0, src1, naive_bf16, true);
        const xdna_test::ErrorMetrics mb = xdna_test::compute_error_metrics(naive_bf16, ref_bf16);
        std::snprintf(label, sizeof(label), "%s bf16-sim matches naive (nmse=%.3e)", tname, mb.nmse);
        expect(mb.nmse < 1e-30 && mb.max_abs <= 1e-12, label);

        // BF16 simulation must actually change the result for full-precision F32 input.
        const xdna_test::ErrorMetrics md = xdna_test::compute_error_metrics(ref, ref_bf16);
        std::snprintf(label, sizeof(label), "%s bf16-sim perturbs result (nmse=%.3e)", tname, md.nmse);
        expect(md.nmse > 0.0, label);

        std::fprintf(stderr, "  [%s] nmse(fp32-vs-bf16sim)=%.3e  max_abs=%.3e\n", tname, md.nmse, md.max_abs);
    }

    // --- shape / type rejection paths
    {
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 8);
        ggml_tensor * b_bad = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 4);
        std::vector<uint8_t> store(256 * 8 * 2, 0), store2(128 * 4 * 4, 0);
        a->data     = store.data();
        b_bad->data = store2.data();

        std::vector<double> out;
        expect(!xdna_test::ref_mul_mat_fp64(a, b_bad, out, false), "ref_mul_mat_fp64 rejects K mismatch");

        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 4);
        b->nb[0] = 4;
        b->nb[1] = 256 * 4;
        std::vector<uint8_t> store3(256 * 4 * 4, 0);
        b->data = store3.data();
        expect(xdna_test::ref_mul_mat_fp64(a, b, out, false), "ref_mul_mat_fp64 accepts F16 x F32");
        expect(!xdna_test::ref_mul_mat_fp64(nullptr, b, out, false), "ref_mul_mat_fp64 rejects null src0");
    }

    ggml_free(ctx);
}

// ============================================================================
// 7. Split numerical gates (plan_ggml_xdna.md M1 / M2 / M3)
// ============================================================================
void test_split_numerical_gates() {
    using namespace xdna_test;
    std::fprintf(stderr, "[test] dtype-split numerical gates (BF16 / F16 / Q4_K / Q6_K)\n");

    // The gate constants must match the plan text exactly.
    expect_near("gate BF16 == 1e-5", kGateNmseBf16, 1e-5, 0.0);
    expect_near("gate F16->BF16 == 5e-5", kGateNmseF16ToBf16, 5e-5, 0.0);
    expect_near("gate Q4_K/Q6_K == 3e-5", kGateNmseQ4kQ6k, 3e-5, 0.0);
    expect_near("gate Q4_K/Q6_K cosine == 0.99998", kGateCosineQ4kQ6k, 0.99998, 0.0);
    expect_near("gate FLASH_ATTN_EXT == 5e-4", kGateNmseFlashAttnExt, 5e-4, 0.0);

    expect_near("gate_for_dtype(BF16).nmse", gate_for_dtype(GGML_TYPE_BF16).nmse, 1e-5, 0.0);
    expect_near("gate_for_dtype(F16).nmse", gate_for_dtype(GGML_TYPE_F16).nmse, 5e-5, 0.0);
    expect_near("gate_for_dtype(Q4_K).nmse", gate_for_dtype(GGML_TYPE_Q4_K).nmse, 3e-5, 0.0);
    expect_near("gate_for_dtype(Q6_K).cosine", gate_for_dtype(GGML_TYPE_Q6_K).cosine, 0.99998, 0.0);
    expect_near("gate_for_dtype(flash_attn=true).nmse", gate_for_dtype(GGML_TYPE_F16, true).nmse, 5e-4, 0.0);
    expect_near("gate_for_dtype(flash_attn=true).cosine unbounded",
                gate_for_dtype(GGML_TYPE_F16, true).cosine, 0.0, 0.0);

    // The split must actually distinguish the stages (tightest to loosest):
    //   BF16 1e-5  <  Q4_K/Q6_K 3e-5  <  F16->BF16 5e-5  <  FLASH_ATTN_EXT 5e-4
    expect(gate_for_dtype(GGML_TYPE_BF16).nmse < gate_for_dtype(GGML_TYPE_Q4_K).nmse,
           "BF16 gate stricter than Q4_K gate");
    expect(gate_for_dtype(GGML_TYPE_Q4_K).nmse < gate_for_dtype(GGML_TYPE_F16).nmse,
           "Q4_K gate stricter than F16 gate");
    expect(gate_for_dtype(GGML_TYPE_F16).nmse < gate_for_dtype(GGML_TYPE_F16, true).nmse,
           "F16 gate stricter than FLASH_ATTN_EXT gate");
    expect(gate_for_dtype(GGML_TYPE_Q4_K).nmse == gate_for_dtype(GGML_TYPE_Q6_K).nmse,
           "Q4_K and Q6_K share one gate");

    // ---- verify_gate(): exact pass/fail boundaries -------------------------
    {
        std::vector<double> ref = { 1.0, 2.0, 3.0, 4.0 };
        std::vector<double> test = ref; // identical
        GateResult r = verify_gate(ref, test, gate_for_dtype(GGML_TYPE_BF16), "identical");
        expect(r.pass, "verify_gate accepts identical vectors");
        expect_near("verify_gate identical nmse", r.m.nmse, 0.0, 0.0);
        expect_near("verify_gate identical cosine", r.m.cosine, 1.0, 1e-15);

        // Perturb by a magnitude that lands just inside / outside the BF16 budget.
        std::vector<double> near_ok = ref;
        near_ok[0] += 1e-3 * std::sqrt(1e-5 / 4.0); // tiny => well inside
        expect(verify_gate(ref, near_ok, gate_for_dtype(GGML_TYPE_BF16), "near").pass,
               "verify_gate accepts a tiny perturbation");

        std::vector<double> bad = { -1.0, 2.0, 3.0, 4.0 }; // sign flip on one element
        GateResult rb = verify_gate(ref, bad, gate_for_dtype(GGML_TYPE_BF16), "flipped");
        expect(!rb.pass, "verify_gate rejects a sign flip");
        expect(rb.m.nmse > 1e-5, "verify_gate reports NMSE above the gate");
        expect(!rb.detail.empty(), "verify_gate renders a diagnostic");

        // Cosine-only gate (Q4_K/Q6_K): a uniformly scaled vector has cosine == 1
        // but a huge NMSE, so the NMSE bound must still fail it.
        std::vector<double> scaled = { 2.0, 4.0, 6.0, 8.0 };
        GateResult rs = verify_gate(ref, scaled, gate_for_dtype(GGML_TYPE_Q4_K), "scaled");
        expect(!rs.pass, "verify_gate rejects uniformly scaled output on NMSE");
        expect_near("scaled cosine == 1", rs.m.cosine, 1.0, 1e-12);

        // Excessive cosine threshold must reject even a good match.
        GateTolerance strict{ 1e-5, 1.0000001 };
        expect(!verify_gate(ref, ref, strict, "impossible-cosine").pass,
               "verify_gate honours an impossible cosine bound");
    }

    // ---- cross-check each gate against ref_mul_mat_fp64 -------------------
    // The FP64 oracle differs from itself by 0 by construction, so this pins the
    // verifier wiring end to end (decode -> widen -> accumulate -> metrics).
    ggml_context * ctx = make_ctx();
    const int64_t K = 256;
    const int64_t N = 32;
    const int64_t M = 16;

    for (ggml_type type : { GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        const char * tname = ggml_type_name(type);

        std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
        for (int64_t n = 0; n < N; ++n) {
            for (int64_t k = 0; k < K; ++k) {
                wf[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k));
            }
        }

        std::vector<uint8_t> qbytes(ggml_row_size(type, K) * static_cast<size_t>(N));
        ggml_quantize_chunk(type, wf.data(), qbytes.data(), 0, N, K, nullptr);

        ggml_tensor * src0 = ggml_new_tensor_2d(ctx, type, K, N);
        src0->nb[0] = ggml_type_size(type);
        src0->nb[1] = ggml_row_size(type, K);
        src0->nb[2] = src0->nb[1] * static_cast<size_t>(N);
        src0->nb[3] = src0->nb[2];
        src0->data  = qbytes.data();

        std::vector<float> af(static_cast<size_t>(K) * static_cast<size_t>(M));
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t k = 0; k < K; ++k) {
                af[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                    std::cos(0.013f * static_cast<float>(k) + 0.37f * static_cast<float>(m));
            }
        }
        ggml_tensor * src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        src1->data = af.data();

        std::vector<double> ref;
        char label[160];
        std::snprintf(label, sizeof(label), "%s gate path ref_mul_mat_fp64", tname);
        expect(xdna_test::ref_mul_mat_fp64(src0, src1, ref, true), label);

        // The FP64 oracle against itself is exact, so every dtype gate must pass.
        GateResult r = verify_gate(ref, ref, gate_for_dtype(type), tname);
        std::snprintf(label, sizeof(label), "%s self-consistency passes its gate (%s)", tname, r.detail.c_str());
        expect(r.pass, label);

        // And a 1% relative perturbation must be rejected by every gate.
        std::vector<double> perturbed = ref;
        for (double & v : perturbed) {
            v *= 1.01;
        }
        std::snprintf(label, sizeof(label), "%s rejects 1%% scale perturbation", tname);
        expect(!verify_gate(ref, perturbed, gate_for_dtype(type), tname).pass, label);
    }

    ggml_free(ctx);
}

// ============================================================================
// 8. FP64 FLASH_ATTN_EXT reference (G-K4)
// ============================================================================
void test_ref_flash_attn_ext() {
    using namespace xdna_test;
    std::fprintf(stderr, "[test] ref_flash_attn_ext_fp64 (causal / non-causal)\n");

    ggml_context * ctx = make_ctx();
    const int64_t D  = 64;
    const int64_t M  = 40;   // query positions (prefill)
    const int64_t KV = 40;
    const int64_t H  = 4;
    const int64_t Hk = 2;    // GQA: two query heads per KV head
    const int64_t B  = 1;
    const double  scale = 1.0;

    auto make_f32_4d = [&](std::vector<uint8_t> & store, int64_t n0, int64_t n1, int64_t n2, int64_t n3,
                           uint64_t & seed) {
        ggml_tensor * t = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n0, n1, n2, n3);
        const size_t bytes = static_cast<size_t>(n0 * n1 * n2 * n3) * sizeof(float);
        store.assign(bytes, 0);
        float * p = reinterpret_cast<float *>(store.data());
        for (size_t i = 0; i < bytes / sizeof(float); ++i) {
            seed = (seed * 6364136223846793005ULL + 1442695040888963407ULL);
            p[i] = static_cast<float>(((static_cast<int64_t>(seed) >> 33) % 2000) - 1000) / 1000.0f;
        }
        t->data = store.data();
        return t;
    };

    uint64_t seed = 12345ULL;
    std::vector<uint8_t> qs, ks, vs;
    ggml_tensor * q = make_f32_4d(qs, D, M, H, B, seed);
    ggml_tensor * k = make_f32_4d(ks, D, KV, Hk, B, seed);
    ggml_tensor * v = make_f32_4d(vs, D, KV, Hk, B, seed);

    // ---- Non-causal (no mask) -------------------------------------------
    {
        std::vector<double> ref;
        expect(xdna_test::ref_flash_attn_ext_fp64(q, k, v, nullptr, scale, ref),
               "flash_attn_fp64 non-causal succeeds");
        expect_size("flash_attn_fp64 non-causal size", ref.size(),
                    static_cast<size_t>(D * H * M * B));
        expect(xdna_test::all_finite(ref), "flash_attn_fp64 non-causal finite");

        // Attention output is a convex combination of v rows, so every element
        // must lie inside the actual [min, max] range of the v operand.
        double v_min = std::numeric_limits<double>::infinity();
        double v_max = -std::numeric_limits<double>::infinity();
        {
            std::vector<float> vdec(static_cast<size_t>(D), 0.0f);
            for (int64_t i3 = 0; i3 < B; ++i3) {
                for (int64_t i2 = 0; i2 < Hk; ++i2) {
                    for (int64_t i1 = 0; i1 < KV; ++i1) {
                        const char * row = static_cast<const char *>(v->data)
                                         + i3 * static_cast<int64_t>(v->nb[3])
                                         + i2 * static_cast<int64_t>(v->nb[2])
                                         + i1 * static_cast<int64_t>(v->nb[1]);
                        if (!xdna_test::ref_decode_row(v, row, vdec.data(), D)) {
                            continue;
                        }
                        for (int64_t d = 0; d < D; ++d) {
                            v_min = std::min(v_min, static_cast<double>(vdec[static_cast<size_t>(d)]));
                            v_max = std::max(v_max, static_cast<double>(vdec[static_cast<size_t>(d)]));
                        }
                    }
                }
            }
        }
        bool in_range = true;
        for (double x : ref) {
            in_range = in_range && (x >= v_min - 1e-9 && x <= v_max + 1e-9);
        }
        expect(in_range, "flash_attn_fp64 non-causal output is a convex combination of v");

        GateResult r = verify_gate(ref, ref, gate_for_dtype(GGML_TYPE_F16, true), "flash-self");
        expect(r.pass, "flash_attn_fp64 self-consistency within G-K4 gate");
    }

    // ---- Causal mask (additive -inf above the diagonal) ------------------
    {
        // ggml's mask layout is [KV, M] for a single head-group: mask[m][kv].
        std::vector<uint8_t> ms;
        ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, KV, M, 1, 1);
        const size_t mbytes = static_cast<size_t>(KV * M) * sizeof(ggml_fp16_t);
        ms.assign(mbytes, 0);
        ggml_fp16_t * mp = reinterpret_cast<ggml_fp16_t *>(ms.data());
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t kv = 0; kv < KV; ++kv) {
                // causal: allowed when kv <= m
                mp[static_cast<size_t>(m) * static_cast<size_t>(KV) + static_cast<size_t>(kv)] =
                    (kv <= m) ? ggml_fp32_to_fp16(0.0f)
                              : ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity());
            }
        }
        mask->data = ms.data();

        std::vector<double> ref_causal;
        expect(xdna_test::ref_flash_attn_ext_fp64(q, k, v, mask, scale, ref_causal),
               "flash_attn_fp64 causal succeeds");
        expect_size("flash_attn_fp64 causal size", ref_causal.size(),
                    static_cast<size_t>(D * H * M * B));
        expect(xdna_test::all_finite(ref_causal), "flash_attn_fp64 causal finite (no NaN from -inf)");

        // Row 0 can only attend to kv == 0, so out[.,0] must equal v[.,0] for the
        // matching KV head exactly (single-element softmax).
        size_t max_bad = 0;
        std::vector<float> vdec(static_cast<size_t>(D), 0.0f);
        for (int64_t h = 0; h < H; ++h) {
            const int64_t hk = h / (H / Hk);
            const char * vrow = static_cast<const char *>(v->data)
                              + hk * static_cast<int64_t>(v->nb[2]);
            expect(xdna_test::ref_decode_row(v, vrow, vdec.data(), D), "decode v row 0");
            const double * orow = ref_causal.data() +
                (static_cast<size_t>(h) * static_cast<size_t>(M)) * static_cast<size_t>(D);
            for (int64_t d = 0; d < D; ++d) {
                max_bad += (std::fabs(orow[d] - static_cast<double>(vdec[static_cast<size_t>(d)])) > 1e-12) ? 1 : 0;
            }
        }
        expect(max_bad == 0, "causal row 0 equals v row 0 exactly");

        // Causal output must differ from non-causal (the mask is actually applied).
        std::vector<double> ref_noncausal;
        expect(xdna_test::ref_flash_attn_ext_fp64(q, k, v, nullptr, scale, ref_noncausal),
               "flash_attn_fp64 non-causal for comparison");
        const xdna_test::ErrorMetrics diff = xdna_test::compute_error_metrics(ref_noncausal, ref_causal);
        expect(diff.nmse > 0.0, "causal mask changes the result");

        // Sanity: the causal/non-causal difference lands in a plausible range.
        char label[160];
        std::snprintf(label, sizeof(label), "causal vs non-causal NMSE in (0, 1) (got %.3e)", diff.nmse);
        expect(diff.nmse > 0.0 && diff.nmse < 1.0, label);
    }

    // ---- Shape / argument rejection --------------------------------------
    {
        std::vector<double> out;
        expect(!xdna_test::ref_flash_attn_ext_fp64(nullptr, k, v, nullptr, scale, out),
               "flash_attn_fp64 rejects null q");
        expect(!xdna_test::ref_flash_attn_ext_fp64(q, nullptr, v, nullptr, scale, out),
               "flash_attn_fp64 rejects null k");
        expect(!xdna_test::ref_flash_attn_ext_fp64(q, k, nullptr, nullptr, scale, out),
               "flash_attn_fp64 rejects null v");

        // D mismatch between q and k.
        std::vector<uint8_t> bad_s;
        uint64_t s2 = 99ULL;
        ggml_tensor * k_bad = make_f32_4d(bad_s, D + 16, KV, Hk, B, s2);
        expect(!xdna_test::ref_flash_attn_ext_fp64(q, k_bad, v, nullptr, scale, out),
               "flash_attn_fp64 rejects q/k D mismatch");
    }

    // ---- read_flash_attn_ext_fp64 roundtrip ------------------------------
    {
        std::vector<double> ref;
        expect(xdna_test::ref_flash_attn_ext_fp64(q, k, v, nullptr, scale, ref),
               "flash_attn_fp64 for readback");

        // Build an output tensor that already holds the reference in the tensor's
        // natural [D, H, M, B] layout. The oracle stores (b, h, m, d)-major, while
        // a contiguous [D, H, M, B] ggml tensor is (b, m, h, d)-major, so the copy
        // must go through the index mapping rather than a flat memcpy.
        ggml_tensor * out = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, M, B);
        std::vector<float> outf(static_cast<size_t>(D * H * M * B), 0.0f);
        for (int64_t b = 0; b < B; ++b) {
            for (int64_t m = 0; m < M; ++m) {
                for (int64_t h = 0; h < H; ++h) {
                    for (int64_t d = 0; d < D; ++d) {
                        const size_t src = ((static_cast<size_t>(b) * static_cast<size_t>(H) +
                                             static_cast<size_t>(h)) * static_cast<size_t>(M) +
                                            static_cast<size_t>(m)) * static_cast<size_t>(D) +
                                           static_cast<size_t>(d);
                        const size_t dst = ((static_cast<size_t>(b) * static_cast<size_t>(M) +
                                             static_cast<size_t>(m)) * static_cast<size_t>(H) +
                                            static_cast<size_t>(h)) * static_cast<size_t>(D) +
                                           static_cast<size_t>(d);
                        outf[dst] = static_cast<float>(ref[src]);
                    }
                }
            }
        }
        out->data = outf.data();

        std::vector<double> back;
        expect(xdna_test::read_flash_attn_ext_fp64(out, back), "read_flash_attn_ext_fp64 succeeds");
        expect_size("read_flash_attn_ext_fp64 size", back.size(), ref.size());
        // The F32 output tensor quantizes the FP64 oracle, so readback must agree
        // to float precision element-wise (not bit-exactly in double).
        const xdna_test::ErrorMetrics rt = xdna_test::compute_error_metrics(ref, back);
        expect(rt.nmse < 1e-14,
               "read_flash_attn_ext_fp64 roundtrip matches to float precision");
    }

    ggml_free(ctx);
}

} // namespace

int main() {
    std::fprintf(stderr, "=== ggml-xdna: ref_gemm_fp64 unit tests ===\n");

    test_pad();
    test_f32_to_bf16();
    test_staging_f32();
    test_staging_bf16_f16();
    test_unstage();
    test_moe();
    test_ref_mul_mat();
    test_split_numerical_gates();
    test_ref_flash_attn_ext();

    std::fprintf(stderr, "\n=== %d checks, %d failure(s) ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::fprintf(stderr, "RESULT: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "RESULT: FAIL\n");
    return 1;
}
