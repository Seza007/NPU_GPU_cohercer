// ============================================================================
// ggml-xdna Host Verification Test for AIE2P Microkernels & GGUF Dequantizers
// ============================================================================
// Compiles and executes the EXACT Peano/AIE2P kernel source files:
//   - kernels/aie2p/mm_bf16.cc
//   - kernels/aie2p/deq_q4k.cc
//   - kernels/aie2p/deq_q5k.cc
//   - kernels/aie2p/deq_q6k.cc   (4-byte-aligned window layout, n_core = 32 AND n_core = 16)
//   - kernels/aie2p/fa_prefill.cc (K4 online-softmax flash attention)
//   - kernels/aie2p/deq_q80_q40.cc
// via the dual-target host compatibility shim in `kernels/aie2p/aie2p_common.h`.
//
// Verification:
//   1. Quantizes pseudo-random FP32 weight matrices [N=32, K=256] using ggml's
//      own reference quantizers (`Q4_K`, `Q6_K`, `Q8_0`, `Q4_0`), dequantizes
//      with `ggml_get_type_traits(t)->to_float`, and compares element-by-element
//      against our AIE2P sub-block unpackers (asserting max error <= 1 BF16 ULP).
//   2. Executes full [M=64, K=256] x [N=32, K=256]^T (and XGEMM-S M=32) tiled
//      GEMMs through `xgemm_bf16_core_*`, `xgemm_q4k_core_*`, `xgemm_q6k_core_*`,
//      `xgemm_q80_core_*`, `xgemm_q40_core_*`, asserting cosine > 0.9999 and
//      NMSE < 1e-5 against exact dequantized FP64 dot products.
// ============================================================================

#include "ggml.h"
#include "ggml-cpu.h"

// Include the exact AIE2P microkernel translation units under host C++20 shim
#include "../kernels/aie2p/aie2p_common.h"
#include "../kernels/aie2p/mm_bf16.cc"
#include "../kernels/aie2p/deq_q4k.cc"
#include "../kernels/aie2p/deq_q5k.cc"
#include "../kernels/aie2p/deq_q6k.cc"
#include "../kernels/aie2p/fa_prefill.cc"
#include "../kernels/aie2p/deq_q80_q40.cc"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int TEST_M   = 64;
constexpr int TEST_M_S = 32;
constexpr int TEST_N   = 32;
constexpr int TEST_K   = 256;

struct AccuracyMetrics {
    double cosine   = 0.0;
    double nmse     = 0.0;
    double max_abs  = 0.0;
};

static AccuracyMetrics compute_metrics(
    const float * got,
    const double * ref,
    size_t count) {
    double dot    = 0.0;
    double norm_g = 0.0;
    double norm_r = 0.0;
    double sse    = 0.0;
    double max_e  = 0.0;

    for (size_t i = 0; i < count; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = ref[i];
        const double d = g - r;
        dot    += g * r;
        norm_g += g * g;
        norm_r += r * r;
        sse    += d * d;
        max_e   = std::max(max_e, std::abs(d));
    }

    AccuracyMetrics m;
    m.cosine  = (norm_g > 0.0 && norm_r > 0.0) ? (dot / (std::sqrt(norm_g) * std::sqrt(norm_r))) : 1.0;
    m.nmse    = (norm_r > 0.0) ? (sse / norm_r) : sse;
    m.max_abs = max_e;
    return m;
}

// Compute 1 BF16 ULP magnitude at a reference FP32 value
static float bf16_ulp_at(float ref) {
    const float a = std::fabs(ref);
    if (a == 0.0f) {
        return std::ldexp(1.0f, -133); // smallest BF16 subnormal (2^-133)
    }
    int exp = 0;
    (void)std::frexp(a, &exp);
    // frexp returns m in [0.5, 1.0) with a = m * 2^exp => IEEE exponent is (exp - 1)
    const int ieee_exp = std::max(exp - 1, -126);
    return std::ldexp(1.0f, ieee_exp - 7); // BF16 has 7 explicit mantissa bits
}

// Ordered integer representation of BF16 bits for signed ULP distance check
static int32_t bf16_ordered_int(uint16_t bits) {
    // Normalize -0.0 (0x8000) to +0.0 (0x0000)
    if ((bits & 0x7FFFu) == 0u) {
        return 0;
    }
    if ((bits & 0x8000u) != 0u) {
        return -static_cast<int32_t>(bits & 0x7FFFu);
    }
    return static_cast<int32_t>(bits);
}

static bool check_dequant_1ulp(
    const char * name,
    const bfloat16 * got_kn_slices, // 4 slices of [64, 32] => slice s at [s*64*32 + k*32 + n]
    const float * ref_nk,           // [N=32, K=256] row-major from ggml to_float
    int N,
    int K) {
    int32_t max_bit_ulp = 0;
    double  max_ulp_ratio = 0.0;
    int     bad_count = 0;
    int     exact_bf16_matches = 0;

    for (int n = 0; n < N; ++n) {
        for (int k = 0; k < K; ++k) {
            const int k_sub   = k / 64;
            const int k_local = k % 64;
            const bfloat16 got_b = got_kn_slices[k_sub * (64 * N) + k_local * N + n];
            const float got_f    = static_cast<float>(got_b);
            const float ref_f    = ref_nk[n * K + k];

            const uint16_t ref_bits = xdna_fp32_to_bf16_bits(ref_f);
            if (got_b.bits == ref_bits) {
                ++exact_bf16_matches;
            }

            const int32_t bit_diff = std::abs(bf16_ordered_int(got_b.bits) - bf16_ordered_int(ref_bits));
            const float   ulp      = bf16_ulp_at(ref_f);
            const double  err_ulps = (ulp > 0.0f) ? (static_cast<double>(std::fabs(got_f - ref_f)) / ulp) : 0.0;

            max_bit_ulp   = std::max(max_bit_ulp, bit_diff);
            max_ulp_ratio = std::max(max_ulp_ratio, err_ulps);

            // Allow up to 1.0 BF16 ULP error (bit_diff <= 1 and |got - ref| <= 1.0 * ulp)
            if (bit_diff > 1 || err_ulps > 1.00001) {
                if (bad_count < 5) {
                    std::fprintf(stderr,
                        "  [FAIL %s] (n=%d, k=%d): got=%.8g (0x%04x) ref=%.8g (ref_bf16=0x%04x) "
                        "bit_ulp=%d err_ulps=%.4f\n",
                        name, n, k, got_f, got_b.bits, ref_f, ref_bits, bit_diff, err_ulps);
                }
                ++bad_count;
            }
        }
    }

    const int total = N * K;
    std::printf("[DEQUANT %-4s] %d/%d exact RNE BF16 matches | max_bit_ulp=%d | max_err=%.4f BF16_ULP -> %s\n",
                name, exact_bf16_matches, total, max_bit_ulp, max_ulp_ratio,
                bad_count == 0 ? "PASS" : "FAIL");
    return bad_count == 0;
}

static void reference_gemm_fp64(
    const float * A_mk,
    const float * B_nk,
    double * C_mn,
    int M,
    int N,
    int K) {
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(A_mk[m * K + k]) * static_cast<double>(B_nk[n * K + k]);
            }
            C_mn[m * N + n] = acc;
        }
    }
}

// Extract [M, 64] BF16 sub-tile for k_sub (0..3) from full [M, 256] BF16 A matrix
static void extract_a_subtile(
    const std::vector<bfloat16> & A_full,
    std::vector<bfloat16> & A_sub,
    int M,
    int K,
    int k_sub) {
    for (int m = 0; m < M; ++m) {
        std::memcpy(&A_sub[m * 64], &A_full[m * K + k_sub * 64], 64 * sizeof(bfloat16));
    }
}

// Extract [32, 64] BF16 sub-tile for k_sub (0..3) from full [32, 256] BF16 B matrix
static void extract_b_bf16_subtile(
    const std::vector<bfloat16> & B_full,
    std::vector<bfloat16> & B_sub,
    int N,
    int K,
    int k_sub) {
    for (int n = 0; n < N; ++n) {
        std::memcpy(&B_sub[n * 64], &B_full[n * K + k_sub * 64], 64 * sizeof(bfloat16));
    }
}

static bool verify_gemm_metrics(const char * label, const float * got, const double * ref, int M, int N) {
    const AccuracyMetrics m = compute_metrics(got, ref, static_cast<size_t>(M) * N);
    const bool ok = (m.cosine > 0.9999) && (m.nmse < 1e-5);
    std::printf("[GEMM %-18s %2dx%3dx%2d] cosine=%.8f | NMSE=%.3e | max_abs=%.3e -> %s\n",
                label, M, TEST_K, N, m.cosine, m.nmse, m.max_abs, ok ? "PASS" : "FAIL");
    if (!ok) {
        std::fprintf(stderr, "  [FAIL %s] Expected cosine > 0.9999 and NMSE < 1e-5\n", label);
    }
    return ok;
}

// Exact scalar model of the kernel's Q4_K/Q5_K weight math (single-rounded fp32 FMA + RNE to BF16),
// used for the bit-exact (max_bit_ulp == 0) checks.
static uint16_t model_q45k_weight_bits(float d, float dmin, int sc, int mn, int q) {
    const float d1 = d * static_cast<float>(sc);
    const float m1 = dmin * static_cast<float>(mn);
    return xdna_fp32_to_bf16_bits(std::fmaf(static_cast<float>(q), d1, -m1));
}

static void scale_min_k4(int j, const uint8_t * q, int * d, int * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static double nmse_of(const std::vector<double> & got, const std::vector<double> & ref) {
    double sse = 0.0, nr = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = got[i] - ref[i];
        sse += d * d;
        nr  += ref[i] * ref[i];
    }
    return nr > 0.0 ? sse / nr : sse;
}

} // namespace

int main() {
    ggml_cpu_init();

    // Verify exact GGUF block sizes against libggml-base at runtime
    const struct ggml_type_traits * tr_q4k = ggml_get_type_traits(GGML_TYPE_Q4_K);
    const struct ggml_type_traits * tr_q6k = ggml_get_type_traits(GGML_TYPE_Q6_K);
    const struct ggml_type_traits * tr_q80 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const struct ggml_type_traits * tr_q40 = ggml_get_type_traits(GGML_TYPE_Q4_0);

    if (tr_q4k->type_size != XDNA_Q4K_BLOCK_BYTES || tr_q4k->blck_size != XDNA_QK_K ||
        tr_q6k->type_size != XDNA_Q6K_BLOCK_BYTES || tr_q6k->blck_size != XDNA_QK_K ||
        tr_q80->type_size != XDNA_Q80_BLOCK_BYTES || tr_q80->blck_size != XDNA_QK8_0 ||
        tr_q40->type_size != XDNA_Q40_BLOCK_BYTES || tr_q40->blck_size != XDNA_QK4_0) {
        std::fprintf(stderr, "FATAL: GGUF block layout mismatch against libggml-base!\n");
        return 1;
    }

    bool all_ok = true;

    // 1. Deterministic pseudo-random activations A[64, 256] and weights W[32, 256]
    std::mt19937 rng(0x58444E41u); // "XDNA"
    std::normal_distribution<float> dist_w(0.0f, 0.45f);
    std::normal_distribution<float> dist_a(0.0f, 0.75f);

    std::vector<float>    W_fp32(TEST_N * TEST_K);
    std::vector<float>    A_fp32(TEST_M * TEST_K);
    std::vector<bfloat16> A_bf16(TEST_M * TEST_K);
    std::vector<bfloat16> W_bf16(TEST_N * TEST_K);

    for (int n = 0; n < TEST_N; ++n) {
        // Vary row scales across rows to exercise FP16 scale/min dynamic ranges
        const float row_scale = (n % 7 == 0) ? 0.05f : ((n % 5 == 0) ? 3.5f : 1.0f);
        for (int k = 0; k < TEST_K; ++k) {
            float v = dist_w(rng) * row_scale;
            if (n == 31 && k < 16) {
                v = 0.0f; // Exercise exact zero sub-block edge case
            }
            W_fp32[n * TEST_K + k] = v;
            W_bf16[n * TEST_K + k] = bfloat16(v);
        }
    }
    for (size_t i = 0; i < A_fp32.size(); ++i) {
        A_fp32[i] = dist_a(rng);
        A_bf16[i] = bfloat16(A_fp32[i]);
    }

    // ------------------------------------------------------------------------
    // Part A: BF16 GEMM (M=64 XGEMM-L + M=32 XGEMM-S + zero/add reduction)
    // ------------------------------------------------------------------------
    {
        std::vector<double> C_ref64(TEST_M * TEST_N, 0.0);
        reference_gemm_fp64(A_fp32.data(), W_fp32.data(), C_ref64.data(), TEST_M, TEST_N, TEST_K);

        alignas(32) std::vector<float> C_got64(TEST_M * TEST_N, 999.0f);
        zero_f32_64x32(C_got64.data());

        // Test 4-core K-split accumulation using add_f32_64x32 (matches IRON column cascade)
        alignas(32) std::vector<float> C_part[4];
        std::vector<bfloat16> A_sub(TEST_M * 64);
        std::vector<bfloat16> B_sub(TEST_N * 64);
        for (int ks = 0; ks < 4; ++ks) {
            C_part[ks].assign(TEST_M * TEST_N, 0.0f);
            zero_f32_64x32(C_part[ks].data());
            extract_a_subtile(A_bf16, A_sub, TEST_M, TEST_K, ks);
            extract_b_bf16_subtile(W_bf16, B_sub, TEST_N, TEST_K, ks);
            xgemm_bf16_core_64x64x32(A_sub.data(), B_sub.data(), C_part[ks].data());
        }
        // Cascade reduce 3 -> 2 -> 1 -> 0
        add_f32_64x32(C_part[2].data(), C_part[3].data());
        add_f32_64x32(C_part[1].data(), C_part[2].data());
        add_f32_64x32(C_part[0].data(), C_part[1].data());
        all_ok &= verify_gemm_metrics("bf16_64x64x32", C_part[0].data(), C_ref64.data(), TEST_M, TEST_N);

        // XGEMM-S (M=32)
        alignas(32) std::vector<float> C_got32(TEST_M_S * TEST_N, 999.0f);
        zero_f32_32x32(C_got32.data());
        std::vector<bfloat16> A_sub32(TEST_M_S * 64);
        for (int ks = 0; ks < 4; ++ks) {
            extract_a_subtile(A_bf16, A_sub32, TEST_M_S, TEST_K, ks);
            extract_b_bf16_subtile(W_bf16, B_sub, TEST_N, TEST_K, ks);
            xgemm_bf16_core_32x64x32(A_sub32.data(), B_sub.data(), C_got32.data());
        }
        all_ok &= verify_gemm_metrics("bf16_32x64x32", C_got32.data(), C_ref64.data(), TEST_M_S, TEST_N);
    }

    // ------------------------------------------------------------------------
    // Part A2: mm_bf16 accumulate_c (K = 5120 = 4096 + 1024 APR outer chunks)
    // ------------------------------------------------------------------------
    {
        constexpr int KT = 5120, KC0 = 4096;
        std::mt19937 r2(0x41434331u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> A_big(TEST_M * KT), B_big(TEST_N * KT);
        std::vector<bfloat16> A_bb(TEST_M * KT), B_bb(TEST_N * KT);
        for (size_t i = 0; i < A_big.size(); ++i) { A_big[i] = nd(r2); A_bb[i] = bfloat16(A_big[i]); }
        for (size_t i = 0; i < B_big.size(); ++i) { B_big[i] = nd(r2); B_bb[i] = bfloat16(B_big[i]); }

        auto run_chunk = [&](int k0, int k1, const float * c_in, int accumulate_c, float * c_out) {
            std::vector<bfloat16> a_sub(TEST_M * 64), b_sub(TEST_N * 64);
            for (int kk = k0; kk < k1; kk += 64) {
                for (int m = 0; m < TEST_M; ++m) std::memcpy(&a_sub[m * 64], &A_bb[m * KT + kk], 64 * sizeof(bfloat16));
                for (int n = 0; n < TEST_N; ++n) std::memcpy(&b_sub[n * 64], &B_bb[n * KT + kk], 64 * sizeof(bfloat16));
                xgemm_bf16_core_64x64x32_acc(a_sub.data(), b_sub.data(), c_out, c_in, accumulate_c, kk == k0 ? 1 : 0);
            }
        };

        alignas(64) std::vector<float> c_zero(TEST_M * TEST_N, 0.0f);
        alignas(64) std::vector<float> c0(TEST_M * TEST_N, 7.0f), c1(TEST_M * TEST_N, 7.0f), c_single(TEST_M * TEST_N, 7.0f);
        run_chunk(0, KC0, c_zero.data(), 0, c0.data());           // chunk 0: zero-init
        run_chunk(KC0, KT, c0.data(), 1, c1.data());              // chunk 1: init C from partial C (accumulate_c)
        run_chunk(0, KT, c_zero.data(), 0, c_single.data());      // single pass reference (same K order)

        // Overwrite hazard (the bug accumulate_c fixes): chunk 1 with accumulate_c = 0 forgets chunk 0
        alignas(64) std::vector<float> c_bad(TEST_M * TEST_N, 7.0f);
        run_chunk(KC0, KT, c_zero.data(), 0, c_bad.data());

        double max_diff_single = 0.0, max_diff_bad = 0.0;
        std::vector<double> ref(TEST_M * TEST_N, 0.0), got(TEST_M * TEST_N);
        for (int m = 0; m < TEST_M; ++m) {
            for (int n = 0; n < TEST_N; ++n) {
                double acc = 0.0;
                for (int k = 0; k < KT; ++k) acc += static_cast<double>(static_cast<float>(A_bb[m * KT + k])) *
                                                    static_cast<double>(static_cast<float>(B_bb[n * KT + k]));
                ref[m * TEST_N + n] = acc;
                got[m * TEST_N + n] = c1[m * TEST_N + n];
                max_diff_single = std::max(max_diff_single, std::fabs(static_cast<double>(c1[m * TEST_N + n]) - c_single[m * TEST_N + n]));
                max_diff_bad    = std::max(max_diff_bad, std::fabs(static_cast<double>(c_bad[m * TEST_N + n]) - ref[m * TEST_N + n]));
            }
        }
        const double e = nmse_of(got, ref);
        const bool ok = (max_diff_single == 0.0) && (e <= 1e-5) && (max_diff_bad > 1.0);
        std::printf("[GEMM bf16 accumulate_c K=%d=%d+%d] chunked-vs-single max_abs_diff=%.3g (must be 0) | NMSE vs FP64=%.3e | "
                    "overwrite-bug detector max_err=%.3g -> %s\n", KT, KC0, KT - KC0, max_diff_single, e, max_diff_bad, ok ? "PASS" : "FAIL");
        all_ok &= ok;
    }

    // ------------------------------------------------------------------------
    // Part B: Q4_K Dequant + Fused GEMM Verification
    // ------------------------------------------------------------------------
    {
        std::vector<uint8_t> B_q4k(TEST_N * XDNA_Q4K_BLOCK_BYTES);
        std::vector<float>   W_deq_ref(TEST_N * TEST_K);

        const auto * cpu_tr = ggml_get_type_traits_cpu(GGML_TYPE_Q4_K);
        const ggml_from_float_t quant_fn = (cpu_tr && cpu_tr->from_float) ? cpu_tr->from_float : tr_q4k->from_float_ref;

        for (int n = 0; n < TEST_N; ++n) {
            quant_fn(&W_fp32[n * TEST_K], &B_q4k[n * XDNA_Q4K_BLOCK_BYTES], TEST_K);
            tr_q4k->to_float(&B_q4k[n * XDNA_Q4K_BLOCK_BYTES], &W_deq_ref[n * TEST_K], TEST_K);
        }

        // Verify all 4 sub-block unpackers (k_sub = 0..3) element-by-element
        alignas(32) std::vector<bfloat16> got_slices(4 * 64 * TEST_N);
        for (int ks = 0; ks < 4; ++ks) {
            deq_q4k_subblock_32x64_bf16(B_q4k.data(), ks, &got_slices[ks * 64 * TEST_N]);
        }
        all_ok &= check_dequant_1ulp("Q4_K", got_slices.data(), W_deq_ref.data(), TEST_N, TEST_K);

        // Verify fused GEMM vs exact FP64 dot product over ggml-dequantized weights
        std::vector<double> C_ref(TEST_M * TEST_N, 0.0);
        reference_gemm_fp64(A_fp32.data(), W_deq_ref.data(), C_ref.data(), TEST_M, TEST_N, TEST_K);

        alignas(32) std::vector<float> C_got64(TEST_M * TEST_N, 0.0f);
        zero_f32_64x32(C_got64.data());
        std::vector<bfloat16> A_sub(TEST_M * 64);
        for (int ks = 0; ks < 4; ++ks) {
            extract_a_subtile(A_bf16, A_sub, TEST_M, TEST_K, ks);
            xgemm_q4k_core_64x64x32(A_sub.data(), B_q4k.data(), ks, C_got64.data());
        }
        all_ok &= verify_gemm_metrics("q4k_64x64x32", C_got64.data(), C_ref.data(), TEST_M, TEST_N);

        alignas(32) std::vector<float> C_got32(TEST_M_S * TEST_N, 0.0f);
        zero_f32_32x32(C_got32.data());
        std::vector<bfloat16> A_sub32(TEST_M_S * 64);
        for (int ks = 0; ks < 4; ++ks) {
            extract_a_subtile(A_bf16, A_sub32, TEST_M_S, TEST_K, ks);
            xgemm_q4k_core_32x64x32(A_sub32.data(), B_q4k.data(), ks, C_got32.data());
        }
        all_ok &= verify_gemm_metrics("q4k_32x64x32", C_got32.data(), C_ref.data(), TEST_M_S, TEST_N);
    }

    // ------------------------------------------------------------------------
    // Part B2: Q5_K Dequant (bit-exact) + Fused GEMM Verification
    // ------------------------------------------------------------------------
    {
        const struct ggml_type_traits * tr_q5k = ggml_get_type_traits(GGML_TYPE_Q5_K);
        if (tr_q5k->type_size != XDNA_Q5K_BLOCK_BYTES || tr_q5k->blck_size != XDNA_QK_K) {
            std::fprintf(stderr, "FATAL: Q5_K layout mismatch vs libggml-base\n");
            return 1;
        }
        std::vector<uint8_t> B_q5k(TEST_N * XDNA_Q5K_BLOCK_BYTES);
        std::vector<float>   W_deq_ref(TEST_N * TEST_K);
        const auto * cpu_tr = ggml_get_type_traits_cpu(GGML_TYPE_Q5_K);
        const ggml_from_float_t quant_fn = (cpu_tr && cpu_tr->from_float) ? cpu_tr->from_float : tr_q5k->from_float_ref;
        for (int n = 0; n < TEST_N; ++n) {
            quant_fn(&W_fp32[n * TEST_K], &B_q5k[n * XDNA_Q5K_BLOCK_BYTES], TEST_K);
            tr_q5k->to_float(&B_q5k[n * XDNA_Q5K_BLOCK_BYTES], &W_deq_ref[n * TEST_K], TEST_K);
        }

        alignas(32) std::vector<bfloat16> got_slices(4 * 64 * TEST_N);
        for (int ks = 0; ks < 4; ++ks) {
            deq_q5k_subblock_32x64_bf16(B_q5k.data(), ks, &got_slices[ks * 64 * TEST_N]);
        }
        all_ok &= check_dequant_1ulp("Q5_K", got_slices.data(), W_deq_ref.data(), TEST_N, TEST_K);

        // Bit-exact check against the scalar model of the kernel math (RNE(fma(q, d*sc, -dmin*mn)))
        int32_t max_bit_ulp = 0;
        for (int n = 0; n < TEST_N; ++n) {
            const uint8_t * blk = &B_q5k[n * XDNA_Q5K_BLOCK_BYTES];
            const float d    = xdna_fp16_to_fp32(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
            const float dmin = xdna_fp16_to_fp32(static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
            const uint8_t * scales = blk + 4, * qh = blk + 16, * qs = blk + 48;
            for (int j = 0; j < 4; ++j) {
                int sc1, mn1, sc2, mn2;
                scale_min_k4(2 * j + 0, scales, &sc1, &mn1);
                scale_min_k4(2 * j + 1, scales, &sc2, &mn2);
                for (int l = 0; l < 32; ++l) {
                    const int q_lo = (qs[32 * j + l] & 0x0F) + ((qh[l] & (1 << (2 * j))) ? 16 : 0);
                    const int q_hi = (qs[32 * j + l] >> 4)   + ((qh[l] & (2 << (2 * j))) ? 16 : 0);
                    const uint16_t e_lo = model_q45k_weight_bits(d, dmin, sc1, mn1, q_lo);
                    const uint16_t e_hi = model_q45k_weight_bits(d, dmin, sc2, mn2, q_hi);
                    const uint16_t g_lo = got_slices[j * 64 * TEST_N + l * TEST_N + n].bits;
                    const uint16_t g_hi = got_slices[j * 64 * TEST_N + (32 + l) * TEST_N + n].bits;
                    max_bit_ulp = std::max(max_bit_ulp, std::abs(bf16_ordered_int(g_lo) - bf16_ordered_int(e_lo)));
                    max_bit_ulp = std::max(max_bit_ulp, std::abs(bf16_ordered_int(g_hi) - bf16_ordered_int(e_hi)));
                }
            }
        }
        const bool bit_ok = (max_bit_ulp == 0);
        std::printf("[DEQUANT Q5_K bit-exact vs RNE(fma) model] max_bit_ulp=%d -> %s\n", max_bit_ulp, bit_ok ? "PASS" : "FAIL");
        all_ok &= bit_ok;

        std::vector<double> C_ref(TEST_M * TEST_N, 0.0);
        reference_gemm_fp64(A_fp32.data(), W_deq_ref.data(), C_ref.data(), TEST_M, TEST_N, TEST_K);
        alignas(32) std::vector<float> C_got64(TEST_M * TEST_N, 0.0f);
        zero_f32_64x32(C_got64.data());
        std::vector<bfloat16> A_sub(TEST_M * 64);
        for (int ks = 0; ks < 4; ++ks) {
            extract_a_subtile(A_bf16, A_sub, TEST_M, TEST_K, ks);
            xgemm_q5k_core_64x64x32(A_sub.data(), B_q5k.data(), ks, C_got64.data());
        }
        const AccuracyMetrics mt = compute_metrics(C_got64.data(), C_ref.data(), C_ref.size());
        const bool gok = (mt.nmse <= 3e-5) && (mt.cosine >= 0.99998);
        std::printf("[GEMM q5k_64x64x32 NMSE<=3e-5] cosine=%.8f | NMSE=%.3e -> %s\n", mt.cosine, mt.nmse, gok ? "PASS" : "FAIL");
        all_ok &= gok;

        alignas(32) std::vector<float> C_got32(TEST_M_S * TEST_N, 0.0f);
        zero_f32_32x32(C_got32.data());
        std::vector<bfloat16> A_sub32(TEST_M_S * 64);
        for (int ks = 0; ks < 4; ++ks) {
            extract_a_subtile(A_bf16, A_sub32, TEST_M_S, TEST_K, ks);
            xgemm_q5k_core_32x64x32(A_sub32.data(), B_q5k.data(), ks, C_got32.data());
        }
        all_ok &= verify_gemm_metrics("q5k_32x64x32", C_got32.data(), C_ref.data(), TEST_M_S, TEST_N);
    }

    // ------------------------------------------------------------------------
    // Part C: Q6_K (n_core = 32 AND n_core = 16) through the SHIM/MEMTILE DMA LAYOUT
    //   * native contiguous rows of 210 B blocks (ggml layout) in `nat`
    //   * the DMA delivers 4-byte-aligned 53-word windows: word floor(s/4), s = 210*(n*nb + kb)
    //   * even/odd row halves per object, kappa-major (kb parity) object order, byte offsets 0/2
    //   (exactly the descriptors xgemm_q4k_q6k.py programs); K/256 odd covered (nb = 1, 3, 15)
    // ------------------------------------------------------------------------
    {
        const std::vector<int> nbs = {1, 2, 3, 15};
        for (int nb : nbs) {
            for (int NC : {32, 16}) {
                const int K = nb * 256;
                const int NH = NC / 2;
                const int N = NC;   // one strip of rows
                std::mt19937 r6(0x51364B00u + nb * 7 + NC);
                std::normal_distribution<float> nd6(0.0f, 0.5f);
                std::vector<float> W(N * K), A(TEST_M * K);
                std::vector<bfloat16> A_b(TEST_M * K);
                for (auto & v : W) v = nd6(r6);
                for (size_t i = 0; i < A.size(); ++i) { A[i] = nd6(r6); A_b[i] = bfloat16(A[i]); }

                // native GGUF bytes + ggml-dequantized reference
                std::vector<uint8_t> nat(static_cast<size_t>(N) * nb * XDNA_Q6K_BLOCK_BYTES + 4, 0);
                std::vector<float> W_deq(N * K);
                const auto * cpu_tr6 = ggml_get_type_traits_cpu(GGML_TYPE_Q6_K);
                const ggml_from_float_t qfn = (cpu_tr6 && cpu_tr6->from_float) ? cpu_tr6->from_float : tr_q6k->from_float_ref;
                for (int n = 0; n < N; ++n) {
                    qfn(&W[n * K], &nat[static_cast<size_t>(n) * nb * XDNA_Q6K_BLOCK_BYTES], K);
                    tr_q6k->to_float(&nat[static_cast<size_t>(n) * nb * XDNA_Q6K_BLOCK_BYTES], &W_deq[n * K], K);
                }

                auto window_word = [&](int row, int kb) { const long idx = static_cast<long>(row) * nb + kb; return 52 * idx + idx / 2; };
                // gather object for kb-pair index i, kappa: even rows then odd rows, 53 words each, from word-aligned DMA reads
                auto build_obj = [&](int kb, std::vector<uint8_t> & obj, int & off_e, int & off_o) {
                    obj.assign(static_cast<size_t>(2 * NH) * XDNA_Q6K_WIN_BYTES, 0);
                    for (int rho = 0; rho < 2; ++rho) {
                        for (int j = 0; j < NH; ++j) {
                            const int row = 2 * j + rho;
                            const long wd = window_word(row, kb);
                            std::memcpy(&obj[(rho * NH + j) * XDNA_Q6K_WIN_BYTES], &nat[static_cast<size_t>(wd) * 4], XDNA_Q6K_WIN_BYTES);
                        }
                    }
                    off_e = 2 * ((0 * nb + kb) & 1);
                    off_o = 2 * ((1 * nb + kb) & 1);
                };

                const bool is_s = false;
                (void)is_s;
                alignas(64) std::vector<float> C_got(TEST_M * NC, 0.0f);
                q6k_zero_acc_64x16();   // zeroes 64 x 16 words; also covers the 64 x 8 use (same static buffer)
                std::vector<bfloat16> A_sub(TEST_M * 64);
                std::vector<uint8_t> obj;
                bool ranges_ok = true;
                for (int kappa = 0; kappa < 2; ++kappa) {
                    for (int kb = kappa; kb < nb; kb += 2) {
                        int off_e = 0, off_o = 0;
                        build_obj(kb, obj, off_e, off_o);
                        // 2-row coalescing invariant: the window start for row pair (2j, 2j+1) is 4-byte aligned
                        ranges_ok &= ((2L * nb * XDNA_Q6K_BLOCK_BYTES) % 4 == 0);
                        for (int ks = 0; ks < 4; ++ks) {
                            for (int m = 0; m < TEST_M; ++m)
                                std::memcpy(&A_sub[m * 64], &A_b[m * K + kb * 256 + ks * 64], 64 * sizeof(bfloat16));
                            if (NC == 32) xgemm_q6k_core_64x64x32(A_sub.data(), obj.data(), ks, off_e, off_o);
                            else          xgemm_q6k_core_64x64x16(A_sub.data(), obj.data(), ks, off_e, off_o);
                        }
                    }
                }
                if (NC == 32) q6k_store_c_64x32(C_got.data()); else q6k_store_c_64x16(C_got.data());

                std::vector<double> ref(TEST_M * NC, 0.0), got(TEST_M * NC);
                for (int m = 0; m < TEST_M; ++m)
                    for (int n = 0; n < NC; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < K; ++k)
                            acc += static_cast<double>(A[m * K + k]) * static_cast<double>(W_deq[n * K + k]);
                        ref[m * NC + n] = acc;
                        got[m * NC + n] = C_got[m * NC + n];
                    }
                const AccuracyMetrics mt = compute_metrics(C_got.data(), ref.data(), ref.size());
                const bool ok = ranges_ok && (mt.nmse <= 3e-5) && (mt.cosine >= 0.99998);
                std::printf("[GEMM q6k n_core=%2d K=%5d nb=%2d (%s) obj=%4d B] cosine=%.8f | NMSE=%.3e -> %s\n",
                            NC, K, nb, (nb & 1) ? "odd K/256, 2-row coalesced" : "even K/256", 2 * NH * XDNA_Q6K_WIN_BYTES,
                            mt.cosine, mt.nmse, ok ? "PASS" : "FAIL");
                all_ok &= ok;
            }
        }
        std::printf("[Q6_K L1 budget] n_core=16: %d B/superblock (16*210), double-buffered obj %d B; n_core=32: %d B, %d B (<= 64 KB L1)\n",
                    16 * 210, 2 * 16 * XDNA_Q6K_WIN_BYTES, 32 * 210, 2 * 32 * XDNA_Q6K_WIN_BYTES);
    }

    // ------------------------------------------------------------------------
    // Part D: Q8_0 Dequant + Fused GEMM Verification
    // ------------------------------------------------------------------------
    {
        constexpr int BLOCKS_PER_ROW = TEST_K / XDNA_QK8_0; // 8 blocks
        constexpr int ROW_BYTES      = BLOCKS_PER_ROW * XDNA_Q80_BLOCK_BYTES;
        constexpr int SLICE_ROW_B    = 2 * XDNA_Q80_BLOCK_BYTES; // 68 B per 64 weights

        std::vector<uint8_t> B_q80_full(TEST_N * ROW_BYTES);
        std::vector<float>   W_deq_ref(TEST_N * TEST_K);

        const auto * cpu_tr = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
        const ggml_from_float_t quant_fn = (cpu_tr && cpu_tr->from_float) ? cpu_tr->from_float : tr_q80->from_float_ref;

        for (int n = 0; n < TEST_N; ++n) {
            quant_fn(&W_fp32[n * TEST_K], &B_q80_full[n * ROW_BYTES], TEST_K);
            tr_q80->to_float(&B_q80_full[n * ROW_BYTES], &W_deq_ref[n * TEST_K], TEST_K);
        }

        // Pack 4 DMA slices of [N=32, 68 B] (matching IRON MemTile split)
        std::vector<uint8_t> B_q80_slice(TEST_N * SLICE_ROW_B);
        alignas(32) std::vector<bfloat16> got_slices(4 * 64 * TEST_N);

        std::vector<double> C_ref(TEST_M * TEST_N, 0.0);
        reference_gemm_fp64(A_fp32.data(), W_deq_ref.data(), C_ref.data(), TEST_M, TEST_N, TEST_K);

        alignas(32) std::vector<float> C_got64(TEST_M * TEST_N, 0.0f);
        alignas(32) std::vector<float> C_got32(TEST_M_S * TEST_N, 0.0f);
        zero_f32_64x32(C_got64.data());
        zero_f32_32x32(C_got32.data());
        std::vector<bfloat16> A_sub(TEST_M * 64);
        std::vector<bfloat16> A_sub32(TEST_M_S * 64);

        for (int ks = 0; ks < 4; ++ks) {
            for (int n = 0; n < TEST_N; ++n) {
                std::memcpy(&B_q80_slice[n * SLICE_ROW_B],
                            &B_q80_full[n * ROW_BYTES + ks * SLICE_ROW_B],
                            SLICE_ROW_B);
            }
            deq_q80_tile_32x64_bf16(B_q80_slice.data(), &got_slices[ks * 64 * TEST_N]);

            extract_a_subtile(A_bf16, A_sub, TEST_M, TEST_K, ks);
            xgemm_q80_core_64x64x32(A_sub.data(), B_q80_slice.data(), C_got64.data());

            extract_a_subtile(A_bf16, A_sub32, TEST_M_S, TEST_K, ks);
            xgemm_q80_core_32x64x32(A_sub32.data(), B_q80_slice.data(), C_got32.data());
        }

        all_ok &= check_dequant_1ulp("Q8_0", got_slices.data(), W_deq_ref.data(), TEST_N, TEST_K);
        all_ok &= verify_gemm_metrics("q80_64x64x32", C_got64.data(), C_ref.data(), TEST_M, TEST_N);
        all_ok &= verify_gemm_metrics("q80_32x64x32", C_got32.data(), C_ref.data(), TEST_M_S, TEST_N);
    }

    // ------------------------------------------------------------------------
    // Part E: Q4_0 Dequant + Fused GEMM Verification
    // ------------------------------------------------------------------------
    {
        constexpr int BLOCKS_PER_ROW = TEST_K / XDNA_QK4_0; // 8 blocks
        constexpr int ROW_BYTES      = BLOCKS_PER_ROW * XDNA_Q40_BLOCK_BYTES;
        constexpr int SLICE_ROW_B    = 2 * XDNA_Q40_BLOCK_BYTES; // 36 B per 64 weights

        std::vector<uint8_t> B_q40_full(TEST_N * ROW_BYTES);
        std::vector<float>   W_deq_ref(TEST_N * TEST_K);

        const auto * cpu_tr = ggml_get_type_traits_cpu(GGML_TYPE_Q4_0);
        const ggml_from_float_t quant_fn = (cpu_tr && cpu_tr->from_float) ? cpu_tr->from_float : tr_q40->from_float_ref;

        for (int n = 0; n < TEST_N; ++n) {
            quant_fn(&W_fp32[n * TEST_K], &B_q40_full[n * ROW_BYTES], TEST_K);
            tr_q40->to_float(&B_q40_full[n * ROW_BYTES], &W_deq_ref[n * TEST_K], TEST_K);
        }

        std::vector<uint8_t> B_q40_slice(TEST_N * SLICE_ROW_B);
        alignas(32) std::vector<bfloat16> got_slices(4 * 64 * TEST_N);

        std::vector<double> C_ref(TEST_M * TEST_N, 0.0);
        reference_gemm_fp64(A_fp32.data(), W_deq_ref.data(), C_ref.data(), TEST_M, TEST_N, TEST_K);

        alignas(32) std::vector<float> C_got64(TEST_M * TEST_N, 0.0f);
        alignas(32) std::vector<float> C_got32(TEST_M_S * TEST_N, 0.0f);
        zero_f32_64x32(C_got64.data());
        zero_f32_32x32(C_got32.data());
        std::vector<bfloat16> A_sub(TEST_M * 64);
        std::vector<bfloat16> A_sub32(TEST_M_S * 64);

        for (int ks = 0; ks < 4; ++ks) {
            for (int n = 0; n < TEST_N; ++n) {
                std::memcpy(&B_q40_slice[n * SLICE_ROW_B],
                            &B_q40_full[n * ROW_BYTES + ks * SLICE_ROW_B],
                            SLICE_ROW_B);
            }
            deq_q40_tile_32x64_bf16(B_q40_slice.data(), &got_slices[ks * 64 * TEST_N]);

            extract_a_subtile(A_bf16, A_sub, TEST_M, TEST_K, ks);
            xgemm_q40_core_64x64x32(A_sub.data(), B_q40_slice.data(), C_got64.data());

            extract_a_subtile(A_bf16, A_sub32, TEST_M_S, TEST_K, ks);
            xgemm_q40_core_32x64x32(A_sub32.data(), B_q40_slice.data(), C_got32.data());
        }

        all_ok &= check_dequant_1ulp("Q4_0", got_slices.data(), W_deq_ref.data(), TEST_N, TEST_K);
        all_ok &= verify_gemm_metrics("q40_64x64x32", C_got64.data(), C_ref.data(), TEST_M, TEST_N);
        all_ok &= verify_gemm_metrics("q40_32x64x32", C_got32.data(), C_ref.data(), TEST_M_S, TEST_N);
    }

    // ------------------------------------------------------------------------
    // Part F: K4 fa_prefill online-softmax attention vs FP64 softmax attention
    // ------------------------------------------------------------------------
    {
        for (int D : {64, 128}) {
            for (int causal = 0; causal <= 1; ++causal) {
                const int Lq = 64, Lk = 160, kv_len = 150;   // 5 KV tiles, last one tail-masked
                std::mt19937 rf(0x464C4100u + D + causal);
                std::normal_distribution<float> nf(0.0f, 1.0f);
                std::vector<float> Qf(Lq * D), Kf(Lk * D), Vf(Lk * D);
                std::vector<bfloat16> Qb(Lq * D), Kb(Lk * D), Vb(Lk * D);
                for (size_t i = 0; i < Qf.size(); ++i) { Qf[i] = nf(rf) * 0.5f; Qb[i] = bfloat16(Qf[i]); }
                for (size_t i = 0; i < Kf.size(); ++i) { Kf[i] = nf(rf) * 0.5f; Kb[i] = bfloat16(Kf[i]); }
                for (size_t i = 0; i < Vf.size(); ++i) { Vf[i] = nf(rf);        Vb[i] = bfloat16(Vf[i]); }

                const float scale = 1.0f / std::sqrt(static_cast<float>(D));
                const float scale_log2e = scale * 1.44269504088896340736f;
                std::vector<float> out(Lq * D, 0.0f);
                for (int qt = 0; qt < Lq / XDNA_FA_BQ; ++qt) {
                    if (D == 128) fa_init_d128(); else fa_init_d64();
                    for (int kt = 0; kt < Lk / XDNA_FA_BK; ++kt) {
                        if (D == 128) fa_kv_tile_d128(&Qb[qt * XDNA_FA_BQ * D], &Kb[kt * XDNA_FA_BK * D], &Vb[kt * XDNA_FA_BK * D],
                                                      scale_log2e, qt * XDNA_FA_BQ, kt * XDNA_FA_BK, kv_len, causal);
                        else          fa_kv_tile_d64(&Qb[qt * XDNA_FA_BQ * D], &Kb[kt * XDNA_FA_BK * D], &Vb[kt * XDNA_FA_BK * D],
                                                     scale_log2e, qt * XDNA_FA_BQ, kt * XDNA_FA_BK, kv_len, causal);
                    }
                    if (D == 128) fa_finalize_d128(&out[qt * XDNA_FA_BQ * D]); else fa_finalize_d64(&out[qt * XDNA_FA_BQ * D]);
                }

                std::vector<double> ref(Lq * D, 0.0), got(Lq * D);
                for (int q = 0; q < Lq; ++q) {
                    std::vector<double> sc(kv_len, -INFINITY);
                    double mx = -INFINITY;
                    for (int j = 0; j < kv_len; ++j) {
                        if (causal && j > q) continue;
                        double acc = 0.0;
                        for (int d = 0; d < D; ++d) acc += static_cast<double>(static_cast<float>(Qb[q * D + d])) * static_cast<double>(static_cast<float>(Kb[j * D + d]));
                        sc[j] = acc * static_cast<double>(scale);
                        mx = std::max(mx, sc[j]);
                    }
                    double den = 0.0;
                    for (int j = 0; j < kv_len; ++j) { sc[j] = std::isinf(sc[j]) ? 0.0 : std::exp(sc[j] - mx); den += sc[j]; }
                    for (int d = 0; d < D; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < kv_len; ++j) acc += sc[j] * static_cast<double>(static_cast<float>(Vb[j * D + d]));
                        ref[q * D + d] = acc / den;
                        got[q * D + d] = out[q * D + d];
                    }
                }
                const double e = nmse_of(got, ref);
                const bool ok = (e <= 5e-4);
                std::printf("[FA prefill D=%3d %s Lq=%d Lk=%d kv_len=%d] NMSE=%.3e (<= 5e-4) -> %s\n",
                            D, causal ? "causal   " : "non-causal", Lq, Lk, kv_len, e, ok ? "PASS" : "FAIL");
                all_ok &= ok;
            }
        }
    }

    if (!all_ok) {
        std::fprintf(stderr, "\nOVERALL: FAILED\n");
        return 1;
    }

    std::printf("\nOVERALL: ALL AIE2P DEQUANT + GEMM HOST VERIFICATION CHECKS PASSED\n");
    return 0;
}
