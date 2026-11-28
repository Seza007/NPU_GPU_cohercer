// ggml-xdna — FP64 reference GEMM + error metrics (header-only helpers)
//
// The AIE2P NPU accumulates FP32 MACs over BF16 (or dequantized integer) inputs.
// To validate it we need a *much* more accurate oracle: this header dequantizes
// ggml tensors with the canonical ggml type traits into FP32, widens each value
// to double and accumulates the dot products in double precision.
//
// All helpers are inline so both tests/ref_gemm_fp64.cpp (standalone unit tests)
// and tests/test_weights_usage.cpp (end-to-end G-WHARN / R-9 tests) can share a
// single implementation.

#pragma once

#include "ggml.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace xdna_test {

// ============================================================================
// Error metrics
// ============================================================================
//
//   nmse    = ||test - ref||^2 / ||ref||^2        (normalised MSE)
//   rel_l2  = sqrt(nmse)                          (relative L2 error)
//   cosine  = <test, ref> / (||test|| * ||ref||)  (1.0 == perfectly aligned)
//   max_abs = max_i |test_i - ref_i|              (worst absolute deviation)
//
struct ErrorMetrics {
    double nmse    = 0.0;
    double cosine  = 0.0;
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

inline ErrorMetrics compute_error_metrics(const double * ref, const double * test, size_t n) {
    ErrorMetrics m;
    if (ref == nullptr || test == nullptr || n == 0) {
        m.cosine = 1.0;
        return m;
    }

    double sum_ref2  = 0.0;
    double sum_err2  = 0.0;
    double sum_test2 = 0.0;
    double sum_dot   = 0.0;
    double max_abs   = 0.0;

    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double t = test[i];
        const double d = t - r;
        sum_ref2  += r * r;
        sum_err2  += d * d;
        sum_test2 += t * t;
        sum_dot   += t * r;
        const double ad = std::fabs(d);
        if (ad > max_abs) {
            max_abs = ad;
        }
    }

    m.max_abs = max_abs;
    if (sum_ref2 > 0.0) {
        m.nmse   = sum_err2 / sum_ref2;
        m.rel_l2 = std::sqrt(m.nmse);
    } else {
        m.nmse   = (sum_err2 > 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
        m.rel_l2 = (sum_err2 > 0.0) ? std::numeric_limits<double>::infinity() : 0.0;
    }

    const double denom = std::sqrt(sum_test2 * sum_ref2);
    if (denom > 0.0) {
        m.cosine = sum_dot / denom;
    } else {
        // Both vectors are all-zero: treat as perfectly correlated.
        m.cosine = (sum_err2 == 0.0) ? 1.0 : 0.0;
    }
    return m;
}

inline ErrorMetrics compute_error_metrics(const std::vector<double> & ref, const std::vector<double> & test) {
    if (ref.size() != test.size()) {
        ErrorMetrics m;
        m.nmse    = std::numeric_limits<double>::infinity();
        m.rel_l2  = std::numeric_limits<double>::infinity();
        m.max_abs = std::numeric_limits<double>::infinity();
        m.cosine  = 0.0;
        return m;
    }
    return compute_error_metrics(ref.data(), test.data(), ref.size());
}

inline std::vector<double> to_double_vector(const std::vector<float> & v) {
    std::vector<double> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<double>(v[i]);
    }
    return out;
}

inline bool all_finite(const std::vector<double> & v) {
    for (double x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// BF16 simulation (matches the AIE2P input staging path)
// ============================================================================

// IEEE-754 round-to-nearest-even float32 -> bfloat16 -> float32. NaNs are
// canonicalised to a quiet NaN so the simulation never produces sNaN traps.
inline float bf16_round(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        u = (u & 0x80000000U) | 0x7fc00000U;
    } else {
        u += 0x7fffU + ((u >> 16) & 1U);
        u &= 0xffff0000U;
    }
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}

// ============================================================================
// Tensor decoding
// ============================================================================

// Decodes `n` elements of one tensor row (or column) into FP32.
//   * F32 is read directly (ggml has no to_float trait for it),
//   * F16 / BF16 / quantized formats go through ggml's canonical dequantizer,
//   * arbitrary nb[0] element strides are honoured for F32 / F16 / BF16,
//   * block-quantized formats require contiguous blocks (nb[0] == type_size).
inline bool ref_decode_row(const ggml_tensor * t, const char * src, float * out, int64_t n) {
    if (t == nullptr || src == nullptr || out == nullptr || n <= 0) {
        return false;
    }

    if (t->type == GGML_TYPE_F32) {
        if (t->nb[0] == sizeof(float)) {
            std::memcpy(out, src, static_cast<size_t>(n) * sizeof(float));
        } else {
            for (int64_t i = 0; i < n; ++i) {
                std::memcpy(out + i, src + static_cast<size_t>(i) * t->nb[0], sizeof(float));
            }
        }
        return true;
    }

    const ggml_type_traits * tt = ggml_get_type_traits(t->type);
    if (tt == nullptr) {
        return false;
    }

    const int64_t blck = ggml_blck_size(t->type);
    if (blck > 1 && (n % blck) != 0) {
        return false; // Quantized dequantizers require whole blocks.
    }

    if (t->nb[0] == ggml_type_size(t->type) && tt->to_float != nullptr) {
        tt->to_float(src, out, n);
        return true;
    }

    // Strided non-block types: decode one element at a time.
    if (t->type == GGML_TYPE_BF16) {
        for (int64_t i = 0; i < n; ++i) {
            uint16_t b;
            std::memcpy(&b, src + static_cast<size_t>(i) * t->nb[0], sizeof(b));
            const uint32_t u = static_cast<uint32_t>(b) << 16;
            std::memcpy(out + i, &u, sizeof(float));
        }
        return true;
    }
    if (t->type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < n; ++i) {
            ggml_fp16_t h;
            std::memcpy(&h, src + static_cast<size_t>(i) * t->nb[0], sizeof(h));
            out[i] = ggml_fp16_to_fp32(h);
        }
        return true;
    }
    return false;
}

inline float ref_tensor_get_f32(const ggml_tensor * t, int64_t i0, int64_t i1) {
    if (t == nullptr || t->data == nullptr) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const char * p = static_cast<const char *>(t->data)
                   + i0 * static_cast<int64_t>(t->nb[0])
                   + i1 * static_cast<int64_t>(t->nb[1]);
    float v = std::numeric_limits<float>::quiet_NaN();
    if (!ref_decode_row(t, p, &v, 1)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return v;
}

// ============================================================================
// FP64 reference GEMM
// ============================================================================
//
// Computes dst[n + m*N] (i.e. the natural ggml dst layout [N = src0->ne[1],
// M = src1->ne[1]]) for a plain MUL_MAT:  dst[n][m] = sum_k src0[k][n] * src1[k][m].
//
//   * src0 may be F32 / F16 / BF16 / Q4_K / Q6_K / Q8_0 / Q4_0 / ... (anything
//     with a canonical to_float trait), one row of K elements per output row;
//   * src1 must be 2D [K, M]; its nb[0] element stride and nb[1] row stride are
//     both honoured;
//   * simulate_bf16_input rounds activations to BF16 before accumulation to
//     model the AIE2P activation staging path exactly.
//
inline bool ref_mul_mat_fp64(
        const ggml_tensor *   src0,
        const ggml_tensor *   src1,
        std::vector<double> & out_fp64,
        bool                  simulate_bf16_input = false) {
    out_fp64.clear();

    if (src0 == nullptr || src1 == nullptr) {
        return false;
    }
    if (src0->data == nullptr || src1->data == nullptr) {
        return false;
    }
    if (src0->ne[0] != src1->ne[0]) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }

    const int64_t K = src0->ne[0];
    const int64_t N = src0->ne[1];
    const int64_t M = src1->ne[1];
    if (K <= 0 || N <= 0 || M <= 0) {
        return false;
    }

    // Decode weights once, widened to double (exact reference operand).
    std::vector<double> w(static_cast<size_t>(N) * static_cast<size_t>(K));
    std::vector<float>  tmp(static_cast<size_t>(K));
    for (int64_t n = 0; n < N; ++n) {
        const char * row = static_cast<const char *>(src0->data)
                         + n * static_cast<int64_t>(src0->nb[1]);
        if (!ref_decode_row(src0, row, tmp.data(), K)) {
            return false;
        }
        double * wrow = w.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
        for (int64_t k = 0; k < K; ++k) {
            wrow[k] = static_cast<double>(tmp[static_cast<size_t>(k)]);
        }
    }

    out_fp64.assign(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0);

    std::vector<double> a(static_cast<size_t>(K));
    for (int64_t m = 0; m < M; ++m) {
        const char * col = static_cast<const char *>(src1->data)
                         + m * static_cast<int64_t>(src1->nb[1]);
        if (!ref_decode_row(src1, col, tmp.data(), K)) {
            return false;
        }
        for (int64_t k = 0; k < K; ++k) {
            const float v = simulate_bf16_input ? bf16_round(tmp[static_cast<size_t>(k)])
                                                : tmp[static_cast<size_t>(k)];
            a[static_cast<size_t>(k)] = static_cast<double>(v);
        }
        for (int64_t n = 0; n < N; ++n) {
            const double * wrow = w.data() + static_cast<size_t>(n) * static_cast<size_t>(K);
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                acc += wrow[k] * a[static_cast<size_t>(k)];
            }
            out_fp64[static_cast<size_t>(n) + static_cast<size_t>(m) * static_cast<size_t>(N)] = acc;
        }
    }

    return true;
}

// ============================================================================
// Split numerical gates (plan_ggml_xdna.md M1 / M3 / M4)
// ============================================================================
//
// The gates are dtype-split because each kernel ladder stage rounds differently:
//
//   M1  G-K1  BF16 weights + BF16 activations        NMSE <= 1e-5
//   M2  F16   F16 weights staged through BF16        NMSE <= 5e-5
//   M3  G-K3  Q4_K / Q6_K native GGUF weights        NMSE <= 3e-5, cos >= 0.99998
//   M4  G-K4  FLASH_ATTN_EXT prefill (FP32 out)      NMSE <= 5e-4
//
struct GateTolerance {
    double nmse   = 0.0;
    double cosine = 0.0; // 0.0 == unbounded (only NMSE is gated)
};

inline GateTolerance gate_for_dtype(ggml_type wtype, bool flash_attn = false) noexcept {
    if (flash_attn) {
        return GateTolerance{ 5e-4, 0.0 };
    }
    switch (wtype) {
        case GGML_TYPE_BF16: return GateTolerance{ 1e-5, 0.0 };
        case GGML_TYPE_F16:  return GateTolerance{ 5e-5, 0.0 };
        case GGML_TYPE_Q4_K: return GateTolerance{ 3e-5, 0.99998 };
        case GGML_TYPE_Q6_K: return GateTolerance{ 3e-5, 0.99998 };
        default:             return GateTolerance{ 1e-4, 0.0 };
    }
}

// Named constants mirroring plan_ggml_xdna.md so a test can assert the exact split.
constexpr double kGateNmseBf16           = 1e-5;   // M1 G-K1
constexpr double kGateNmseF16ToBf16      = 5e-5;   // M2 F16 -> BF16 staging
constexpr double kGateNmseQ4kQ6k         = 3e-5;   // M3 G-K3
constexpr double kGateCosineQ4kQ6k       = 0.99998; // M3 G-K3
constexpr double kGateNmseFlashAttnExt   = 5e-4;   // M4 G-K4

// Evaluates the dtype-split gate and renders a one-line diagnostic. `label` is
// copied verbatim into the failure message so callers get actionable output.
struct GateResult {
    bool         pass = false;
    ErrorMetrics m;
    std::string  detail;
};

inline GateResult verify_gate(
        const std::vector<double> & ref,
        const std::vector<double> & test,
        GateTolerance               tol,
        const char *                label = "") {
    GateResult r;
    r.m = compute_error_metrics(ref, test);
    r.pass = (r.m.nmse <= tol.nmse) && (tol.cosine <= 0.0 || r.m.cosine >= tol.cosine);
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "%s nmse=%.3e (<= %.1e) cosine=%.10f (>= %.5f) max_abs=%.3e",
                  label, r.m.nmse, tol.nmse, r.m.cosine, tol.cosine, r.m.max_abs);
    r.detail = buf;
    return r;
}

// ============================================================================
// FP64 reference FLASH_ATTN_EXT (G-K4)
// ============================================================================
//
// Computes the exact attention for ggml's ggml_flash_attn_ext() layout:
//
//   q    : [D, M,  n_head,    ne3]   contiguous, row-major in D
//   k    : [D, KV, n_head_kv, ne3]
//   v    : [D, KV, n_head_kv, ne3]
//   mask : [KV, M, ne32, ne33]       optional F16 additive mask (skipped if null)
//   out  : [D, n_head, M, ne3]       permuted output layout
//
// out[d, h, m, b] = sum_kv softmax(kv)( q[d,h,m,b] . k[:,kv,hk,b] * scale + mask )
//                                 * v[d,kv,hk,b]
//
// `scale` is applied EXACTLY as ggml does (ops.cpp: `s = s*scale`); callers that
// want the usual 1/sqrt(D) must pass it in themselves. The reference never adds
// an implicit normalisation of its own.
//
// Everything is accumulated in double; inputs are decoded through the same
// ref_decode_row() helper used by ref_mul_mat_fp64 so F16/BF16 tensors work.
inline bool ref_flash_attn_ext_fp64(
        const ggml_tensor *   q,
        const ggml_tensor *   k,
        const ggml_tensor *   v,
        const ggml_tensor *   mask,
        double                scale,
        std::vector<double> & out_fp64) {
    out_fp64.clear();
    if (q == nullptr || k == nullptr || v == nullptr) {
        return false;
    }
    if (q->data == nullptr || k->data == nullptr || v->data == nullptr) {
        return false;
    }

    const int64_t D      = q->ne[0];
    const int64_t M      = q->ne[1];
    const int64_t H      = q->ne[2];
    const int64_t B      = q->ne[3];
    const int64_t KV     = k->ne[1];
    const int64_t H_kv   = k->ne[2];
    if (D <= 0 || M <= 0 || H <= 0 || B <= 0 || KV <= 0 || H_kv <= 0) {
        return false;
    }
    if (k->ne[0] != D || v->ne[0] != D || v->ne[1] != KV || v->ne[2] != H_kv) {
        return false;
    }
    if (H % H_kv != 0 || B % (q->ne[3] > 0 ? q->ne[3] : 1) != 0) {
        return false;
    }

    // Decode q / k / v into a contiguous double copy so the O(D*M*KV) loop is
    // allocation- and stride-free. Layout: [elem-fastest, ...].
    std::vector<double> qd(static_cast<size_t>(D * M * H * B));
    std::vector<double> kd(static_cast<size_t>(D * KV * H_kv * B));
    std::vector<double> vd(static_cast<size_t>(D * KV * H_kv * B));
    std::vector<float>  scratch(static_cast<size_t>(D));

    auto decode_into = [&scratch](const ggml_tensor * t, std::vector<double> & dst,
                                  int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) -> bool {
        for (int64_t i3 = 0; i3 < ne3; ++i3) {
            for (int64_t i2 = 0; i2 < ne2; ++i2) {
                for (int64_t i1 = 0; i1 < ne1; ++i1) {
                    const char * row = static_cast<const char *>(t->data)
                                     + i3 * static_cast<int64_t>(t->nb[3])
                                     + i2 * static_cast<int64_t>(t->nb[2])
                                     + i1 * static_cast<int64_t>(t->nb[1]);
                    if (!ref_decode_row(t, row, scratch.data(), ne0)) {
                        return false;
                    }
                    double * drow = dst.data() + ((static_cast<size_t>(i3) * static_cast<size_t>(ne2) +
                                                   static_cast<size_t>(i2)) * static_cast<size_t>(ne1) +
                                                  static_cast<size_t>(i1)) * static_cast<size_t>(ne0);
                    for (int64_t d = 0; d < ne0; ++d) {
                        drow[d] = static_cast<double>(scratch[static_cast<size_t>(d)]);
                    }
                }
            }
        }
        return true;
    };

    if (!decode_into(q, qd, D, M, H, B) || !decode_into(k, kd, D, KV, H_kv, B) ||
        !decode_into(v, vd, D, KV, H_kv, B)) {
        return false;
    }

    const int64_t ne32 = mask ? mask->ne[2] : 1;
    const int64_t ne33 = mask ? mask->ne[3] : 1;
    if (mask != nullptr && (ne32 <= 0 || ne33 <= 0)) {
        return false;
    }

    out_fp64.assign(static_cast<size_t>(D * H * M * B), 0.0);

    std::vector<double> logits(static_cast<size_t>(KV));
    std::vector<double> probs(static_cast<size_t>(KV));

    for (int64_t b = 0; b < B; ++b) {
        for (int64_t h = 0; h < H; ++h) {
            const int64_t hk = h / (H / H_kv);
            for (int64_t m = 0; m < M; ++m) {
                const double * qrow = qd.data() +
                    ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                         static_cast<size_t>(M) +
                     static_cast<size_t>(m)) * static_cast<size_t>(D);
                double maxl = -std::numeric_limits<double>::infinity();
                for (int64_t kv = 0; kv < KV; ++kv) {
                    const double * krow = kd.data() +
                        ((static_cast<size_t>(b) * static_cast<size_t>(H_kv) + static_cast<size_t>(hk)) *
                             static_cast<size_t>(KV) +
                         static_cast<size_t>(kv)) * static_cast<size_t>(D);
                    double dot = 0.0;
                    for (int64_t d = 0; d < D; ++d) {
                        dot += qrow[d] * krow[d];
                    }
                    double l = dot * scale;  // ggml: `s = s*scale`, no extra 1/sqrt(D)
                    if (mask != nullptr) {
                        // mask[KV, M, ne32, ne33] broadcast over heads / batch.
                        const int64_t mi = (ne32 > 0) ? (m % ne32) : 0;
                        const int64_t bi = (ne33 > 0) ? (b % ne33) : 0;
                        const char * mp = static_cast<const char *>(mask->data)
                                        + bi * static_cast<int64_t>(mask->nb[3])
                                        + mi * static_cast<int64_t>(mask->nb[2])
                                        + m  * static_cast<int64_t>(mask->nb[1])
                                        + kv * static_cast<int64_t>(mask->nb[0]);
                        ggml_fp16_t mv;
                        std::memcpy(&mv, mp, sizeof(mv));
                        l += static_cast<double>(ggml_fp16_to_fp32(mv));
                    }
                    logits[static_cast<size_t>(kv)] = l;
                    if (l > maxl) {
                        maxl = l;
                    }
                }
                double sum = 0.0;
                for (int64_t kv = 0; kv < KV; ++kv) {
                    const double e = std::exp(logits[static_cast<size_t>(kv)] - maxl);
                    probs[static_cast<size_t>(kv)] = e;
                    sum += e;
                }
                const double inv = (sum > 0.0) ? (1.0 / sum) : 0.0;
                double * orow = out_fp64.data() +
                    ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                         static_cast<size_t>(M) +
                     static_cast<size_t>(m)) * static_cast<size_t>(D);
                for (int64_t d = 0; d < D; ++d) {
                    orow[d] = 0.0;
                }
                for (int64_t kv = 0; kv < KV; ++kv) {
                    const double p = probs[static_cast<size_t>(kv)] * inv;
                    const double * vrow = vd.data() +
                        ((static_cast<size_t>(b) * static_cast<size_t>(H_kv) + static_cast<size_t>(hk)) *
                             static_cast<size_t>(KV) +
                         static_cast<size_t>(kv)) * static_cast<size_t>(D);
                    for (int64_t d = 0; d < D; ++d) {
                        orow[d] += p * vrow[d];
                    }
                }
            }
        }
    }
    return true;
}

// Converts a ggml FLASH_ATTN_EXT result tensor ([D, H, M, B]) into the natural
// out_fp64 ordering produced by ref_flash_attn_ext_fp64() (identical layout).
inline bool read_flash_attn_ext_fp64(const ggml_tensor * out, std::vector<double> & dst) {
    dst.clear();
    if (out == nullptr || out->data == nullptr) {
        return false;
    }
    const int64_t D = out->ne[0], H = out->ne[1], M = out->ne[2], B = out->ne[3];
    if (D <= 0 || H <= 0 || M <= 0 || B <= 0) {
        return false;
    }
    dst.assign(static_cast<size_t>(D * H * M * B), 0.0);
    std::vector<float> scratch(static_cast<size_t>(D));
    for (int64_t b = 0; b < B; ++b) {
        for (int64_t m = 0; m < M; ++m) {
            for (int64_t h = 0; h < H; ++h) {
                const char * row = static_cast<const char *>(out->data)
                                 + b * static_cast<int64_t>(out->nb[3])
                                 + m * static_cast<int64_t>(out->nb[2])
                                 + h * static_cast<int64_t>(out->nb[1]);
                if (!ref_decode_row(out, row, scratch.data(), D)) {
                    return false;
                }
                double * drow = dst.data() +
                    ((static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                         static_cast<size_t>(M) +
                     static_cast<size_t>(m)) * static_cast<size_t>(D);
                for (int64_t d = 0; d < D; ++d) {
                    drow[d] = static_cast<double>(scratch[static_cast<size_t>(d)]);
                }
            }
        }
    }
    return true;
}

} // namespace xdna_test
