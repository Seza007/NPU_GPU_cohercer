// ============================================================================
// ggml-xdna AIE2P Flash-Attention Prefill Microkernel (K4)  (fa_prefill.cc)
// ============================================================================
// Online-softmax tiled attention for ONE head (GQA is handled by the host/IRON
// layer routing the same K/V stream to several Q heads):
//
//   O[q, :] = softmax_j( scale * Q[q, :] . K[j, :]  + mask(q, j) ) @ V[j, :]
//
// One call processes a Q tile [BQ = 16, D] against one KV tile [BK = 32, D]:
//   S  = Q K^T                (aie::mmul 8x8x8 bf16 -> fp32 accumulators)
//   S *= scale * log2(e)      (log2 domain: all exps are exp2)
//   mask: causal (k_pos > q_pos) and kv_len tail -> -inf
//   m' = max(m, rowmax(S)); a = 2^(m - m'); P = 2^(S - m') (bf16, aie::exp2)
//   l  = l*a + rowsum(P);   O = O*a + P V   (bf16 mmul, fp32 accumulate)
// State (O, m, l) lives in static L1 buffers across calls (BQ*D*4 B + 128 B):
//   fa_init_d{64,128}() ; fa_kv_tile_d{..}(Q, K, V, scale_log2e, q_start, k_start, kv_len, causal)* ;
//   fa_finalize_d{..}(Out f32 [BQ, D])      (Out = O / l)
// P is rounded to bf16 (it feeds the bf16 PV mmul anyway) and `l` sums the SAME bf16 values so
// the normalization is consistent. Target accuracy: NMSE <= 5e-4 vs FP64 softmax attention.
//
// L1 (D=128): Q 4 KB + K 8 KB + V 8 KB (double-buffered K/V: 32 KB) + O 8 KB + S 2 KB + P 1 KB.
// ============================================================================

#include "aie2p_common.h"

constexpr int XDNA_FA_BQ = 16;
constexpr int XDNA_FA_BK = 32;

alignas(64) static float g_fa_O[XDNA_FA_BQ * 128];
alignas(64) static float g_fa_m[XDNA_FA_BQ];
alignas(64) static float g_fa_l[XDNA_FA_BQ];

// 2^x for 16 values x <= 0, accurate to ~1e-5 relative (well below the bf16 rounding of P).
// The hardware aie::exp2<bfloat16> was measured on real AIE2P silicon to be far too coarse for the
// softmax weights (NMSE 6.3e-4 with the intrinsic vs ~1e-6 on host), even after range reduction, so
// the kernel uses an explicit range reduction x = n + f, f in [0,1), 2^f from a degree-6 Taylor
// polynomial in fp32 Horner form, and an exact 2^n scale built from the IEEE exponent bits.
__attribute__((noinline)) static void fa_exp2_16(const float * XDNA_RESTRICT x, float * XDNA_RESTRICT out) noexcept {
    constexpr float c1 = 0.6931471805599453f, c2 = 0.2402265069591007f, c3 = 0.0555041086648216f,
                    c4 = 0.0096181291076285f, c5 = 0.0013333558146428f, c6 = 0.0001540353039338f;
    for (int e = 0; e < 16; ++e) {
        const float xe = x[e];
        if (xe < -120.0f) {
            out[e] = 0.0f;
            continue;
        }
        int32_t ni = static_cast<int32_t>(xe);          // truncates toward zero
        if (static_cast<float>(ni) > xe) --ni;           // -> floor
        const float f = xe - static_cast<float>(ni);
        float p = c6;
        p = p * f + c5;
        p = p * f + c4;
        p = p * f + c3;
        p = p * f + c2;
        p = p * f + c1;
        p = p * f + 1.0f;
        const uint32_t bits = static_cast<uint32_t>(ni + 127) << 23;
        float pw;
        __builtin_memcpy(&pw, &bits, sizeof(pw));
        out[e] = p * pw;
    }
}

template <int D>
static inline void fa_init() noexcept {
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (int i = 0; i < (XDNA_FA_BQ * D) / 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(64, 128)
    {
        aie::store_v(&g_fa_O[i * 16], z);
    }
    for (int q = 0; q < XDNA_FA_BQ; ++q) {
        g_fa_m[q] = -INFINITY;
        g_fa_l[q] = 0.0f;
    }
}

// S[BQ, BK] = Q[BQ, D] K[BK, D]^T
template <int D>
static inline void fa_qk(const bfloat16 * XDNA_RESTRICT Q, const bfloat16 * XDNA_RESTRICT K,
                         float * XDNA_RESTRICT S) noexcept {
    using MMUL = aie::mmul<8, 8, 8, bfloat16, bfloat16, accfloat>;
    for (int mq = 0; mq < XDNA_FA_BQ / 8; ++mq) {
        for (int nk = 0; nk < XDNA_FA_BK / 8; ++nk) {
            MMUL c;
            for (int d8 = 0; d8 < D / 8; ++d8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(D / 8, D / 8)
            {
                const aie::vector<bfloat16, 64> a = xdna_load_bf16_8x8(Q + (mq * 8) * D + d8 * 8, D);
                const aie::vector<bfloat16, 64> b = aie::transpose(
                    xdna_load_bf16_8x8(K + (nk * 8) * D + d8 * 8, D), 8, 8);
                c.mac(a, b);
            }
            xdna_store_f32_8x8(S + (mq * 8) * XDNA_FA_BK + nk * 8, XDNA_FA_BK, c.template to_vector<float>());
        }
    }
}

// O[BQ, D] += P[BQ, BK] V[BK, D]
template <int D>
static inline void fa_pv(const bfloat16 * XDNA_RESTRICT P, const bfloat16 * XDNA_RESTRICT V,
                         float * XDNA_RESTRICT O) noexcept {
    using MMUL = aie::mmul<8, 8, 8, bfloat16, bfloat16, accfloat>;
    for (int mq = 0; mq < XDNA_FA_BQ / 8; ++mq) {
        for (int nd = 0; nd < D / 8; ++nd) {
            MMUL c(xdna_load_f32_8x8(O + (mq * 8) * D + nd * 8, D));
            for (int k8 = 0; k8 < XDNA_FA_BK / 8; ++k8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(XDNA_FA_BK / 8, XDNA_FA_BK / 8)
            {
                const aie::vector<bfloat16, 64> a = xdna_load_bf16_8x8(P + (mq * 8) * XDNA_FA_BK + k8 * 8, XDNA_FA_BK);
                const aie::vector<bfloat16, 64> b = xdna_load_bf16_8x8(V + (k8 * 8) * D + nd * 8, D);
                c.mac(a, b);
            }
            xdna_store_f32_8x8(O + (mq * 8) * D + nd * 8, D, c.template to_vector<float>());
        }
    }
}

template <int D>
static inline void fa_kv_tile(const bfloat16 * XDNA_RESTRICT Q, const bfloat16 * XDNA_RESTRICT K,
                              const bfloat16 * XDNA_RESTRICT V, float scale_log2e,
                              int32_t q_start, int32_t k_start, int32_t kv_len, int32_t causal) noexcept {
    xdna_set_rne();
    alignas(64) float S[XDNA_FA_BQ * XDNA_FA_BK];
    alignas(64) bfloat16 P[XDNA_FA_BQ * XDNA_FA_BK];

    fa_qk<D>(Q, K, S);

    for (int q = 0; q < XDNA_FA_BQ; ++q) {
        float * s = S + q * XDNA_FA_BK;
        const int q_pos = q_start + q;
        // scale (log2 domain) + masks; row max
        float row_max = -INFINITY;
        for (int j = 0; j < XDNA_FA_BK; ++j) {
            const int k_pos = k_start + j;
            float v = s[j] * scale_log2e;
            if (k_pos >= kv_len || (causal != 0 && k_pos > q_pos)) {
                v = -INFINITY;
            }
            s[j] = v;
            row_max = (v > row_max) ? v : row_max;
        }
        const float m_old = g_fa_m[q];
        const float m_new = (row_max > m_old) ? row_max : m_old;
        float alpha = 1.0f;
        if (m_new == -INFINITY) {
            // fully masked so far: nothing accumulates (P = 0), state unchanged
            for (int j = 0; j < XDNA_FA_BK; ++j) P[q * XDNA_FA_BK + j] = bfloat16(0.0f);
            continue;
        }
        if (m_old != -INFINITY) {
            // alpha = 2^(m_old - m_new) in (0, 1]
            alignas(64) float t[16];
            alignas(64) float r[16];
            for (int e = 0; e < 16; ++e) t[e] = m_old - m_new;
            fa_exp2_16(t, r);
            alpha = r[0];
        } else {
            alpha = 0.0f;   // O and l are still 0
        }

        // P = 2^(S - m_new) (bf16), row sum of the bf16 values
        float rsum = 0.0f;
        for (int hh = 0; hh < XDNA_FA_BK / 16; ++hh) {
            alignas(64) float x[16];
            alignas(64) float r[16];
            for (int e = 0; e < 16; ++e) x[e] = s[hh * 16 + e] - m_new;   // -inf - m_new = -inf -> 0
            fa_exp2_16(x, r);
            for (int e = 0; e < 16; ++e) {
                const bfloat16 pb = bfloat16(r[e]);
                P[q * XDNA_FA_BK + hh * 16 + e] = pb;
                rsum += static_cast<float>(pb);
            }
        }
        g_fa_l[q] = g_fa_l[q] * alpha + rsum;
        g_fa_m[q] = m_new;

        // O[q, :] *= alpha
        if (alpha != 1.0f) {
            for (int i = 0; i < D / 16; ++i) {
                const aie::vector<float, 16> o = aie::load_v<16>(&g_fa_O[q * D + i * 16]);
                aie::store_v(&g_fa_O[q * D + i * 16], xdna_vec_mul_f32<16>(o, alpha));
            }
        }
    }

    fa_pv<D>(P, V, g_fa_O);
}

template <int D>
static inline void fa_finalize(float * XDNA_RESTRICT Out) noexcept {
    for (int q = 0; q < XDNA_FA_BQ; ++q) {
        const float l = g_fa_l[q];
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        for (int i = 0; i < D / 16; ++i) {
            const aie::vector<float, 16> o = aie::load_v<16>(&g_fa_O[q * D + i * 16]);
            aie::store_v(Out + q * D + i * 16, xdna_vec_mul_f32<16>(o, inv_l));
        }
    }
}

// ---- IRON entry points -------------------------------------------------------------------
// The KV stream object is [2, BK, D] bf16 (K tile then V tile, staged by the host KV ring).
// KV-tile position and Q-block index are tracked in L1 statics so the core program needs no
// runtime scalar arithmetic: fa_init resets the tile counter, fa_finalize advances the Q block.
static int32_t g_fa_ktile = 0;
static int32_t g_fa_qblk  = 0;

template <int D>
static inline void fa_init_obj() noexcept {
    fa_init<D>();
    g_fa_ktile = 0;
}

template <int D>
static inline void fa_kv_obj(const bfloat16 * Q, const bfloat16 * KV, float scale_log2e, int32_t q_off_core,
                             int32_t q_blk_stride, int32_t kv_len, int32_t causal) noexcept {
    fa_kv_tile<D>(Q, KV, KV + XDNA_FA_BK * D, scale_log2e,
                  g_fa_qblk * q_blk_stride + q_off_core, g_fa_ktile * XDNA_FA_BK, kv_len, causal);
    ++g_fa_ktile;
}

template <int D>
static inline void fa_finalize_obj(float * Out, int32_t n_qb) noexcept {
    fa_finalize<D>(Out);
    ++g_fa_qblk;
    if (g_fa_qblk >= n_qb) g_fa_qblk = 0;
}

extern "C" {

void fa_init_obj_d128() { fa_init_obj<128>(); }
void fa_init_obj_d64()  { fa_init_obj<64>(); }
void fa_kv_obj_d128(const bfloat16 * Q, const bfloat16 * KV, float s, int32_t qo, int32_t qs, int32_t kl, int32_t c) {
    fa_kv_obj<128>(Q, KV, s, qo, qs, kl, c);
}
void fa_kv_obj_d64(const bfloat16 * Q, const bfloat16 * KV, float s, int32_t qo, int32_t qs, int32_t kl, int32_t c) {
    fa_kv_obj<64>(Q, KV, s, qo, qs, kl, c);
}
void fa_finalize_obj_d128(float * Out, int32_t n_qb) { fa_finalize_obj<128>(Out, n_qb); }
void fa_finalize_obj_d64(float * Out, int32_t n_qb)  { fa_finalize_obj<64>(Out, n_qb); }

void fa_init_d128() { fa_init<128>(); }
void fa_init_d64()  { fa_init<64>(); }

void fa_kv_tile_d128(const bfloat16 * Q, const bfloat16 * K, const bfloat16 * V, float scale_log2e,
                     int32_t q_start, int32_t k_start, int32_t kv_len, int32_t causal) {
    fa_kv_tile<128>(Q, K, V, scale_log2e, q_start, k_start, kv_len, causal);
}
void fa_kv_tile_d64(const bfloat16 * Q, const bfloat16 * K, const bfloat16 * V, float scale_log2e,
                    int32_t q_start, int32_t k_start, int32_t kv_len, int32_t causal) {
    fa_kv_tile<64>(Q, K, V, scale_log2e, q_start, k_start, kv_len, causal);
}

void fa_finalize_d128(float * Out) { fa_finalize<128>(Out); }
void fa_finalize_d64(float * Out)  { fa_finalize<64>(Out); }

} // extern "C"
