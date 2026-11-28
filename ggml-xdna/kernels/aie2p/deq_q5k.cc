// ============================================================================
// ggml-xdna AIE2P Native GGUF Q5_K Dequantizer + Fused GEMM (deq_q5k.cc)
// ============================================================================
// Native GGUF `block_q5_K` = 176 bytes / 256 weights (44 x 32-bit words, so the
// Shim/MemTile DMA needs NO alignment tricks - same streaming as Q4_K):
//   offset   0..  1: fp16 d
//   offset   2..  3: fp16 dmin
//   offset   4.. 15: uint8_t scales[12] (6-bit packed scales & mins, as Q4_K)
//   offset  16.. 47: uint8_t qh[32]     (5th bit; bit `b` of qh[l] -> 32-group `b`)
//   offset  48..175: uint8_t qs[128]    (low 4 bits; low nibble = w[0..31], high = w[32..63] per 64-chunk)
//
// Matches llama.cpp `dequantize_row_q5_K` (RNE to BF16 in the kernel):
//   for chunk j in 0..3 (64 weights), is = 2j, u1 = 1 << (2j), u2 = 2 << (2j):
//     d1 = d*sc(is), m1 = dmin*mn(is), d2 = d*sc(is+1), m2 = dmin*mn(is+1)
//     w[64j      + l] = d1 * ((qs[32j + l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - m1
//     w[64j + 32 + l] = d2 * ((qs[32j + l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - m2
// Output `B_out_64x32` is transposed BF16 [K=64, N=32] (4 KB L1 scratch).
// ============================================================================

#include "aie2p_common.h"

#ifndef XDNA_GET_SCALE_MIN_K4_DEFINED
#define XDNA_GET_SCALE_MIN_K4_DEFINED
static inline void xdna_get_scale_min_k4(
    int j, const uint8_t * XDNA_RESTRICT q, uint8_t * XDNA_RESTRICT d, uint8_t * XDNA_RESTRICT m) noexcept {
    if (j < 4) {
        *d = static_cast<uint8_t>(q[j] & 63u);
        *m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}
#endif

extern "C" {

void deq_q5k_subblock_32x64_bf16(
    const uint8_t * XDNA_RESTRICT B_q5k,
    int32_t                       k_sub,
    bfloat16 * XDNA_RESTRICT      B_out_64x32) {
    xdna_set_rne();
    const int is     = k_sub * 2;
    const int qs_off = 48 + k_sub * 32;
    const uint8_t u1 = static_cast<uint8_t>(1u << (2 * k_sub));
    const uint8_t u2 = static_cast<uint8_t>(2u << (2 * k_sub));
    // (qh & u) in {0, u}; scaling by 16/u gives exactly {0, 16}
    const float s1 = 16.0f / static_cast<float>(u1);
    const float s2 = 16.0f / static_cast<float>(u2);

    alignas(32) bfloat16 rows_bf16[8][64];

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * blk = B_q5k + n * XDNA_Q5K_BLOCK_BYTES;

            const float d    = xdna_fp16_to_fp32(xdna_load_u16_unaligned(blk + 0));
            const float dmin = xdna_fp16_to_fp32(xdna_load_u16_unaligned(blk + 2));
            const uint8_t * scales = blk + 4;

            uint8_t sc1 = 0, mn1 = 0, sc2 = 0, mn2 = 0;
            xdna_get_scale_min_k4(is + 0, scales, &sc1, &mn1);
            xdna_get_scale_min_k4(is + 1, scales, &sc2, &mn2);

            const float d1 = d * static_cast<float>(sc1);
            const float m1 = dmin * static_cast<float>(mn1);
            const float d2 = d * static_cast<float>(sc2);
            const float m2 = dmin * static_cast<float>(mn2);

            const aie::vector<uint8_t, 32> qv    = xdna_load_u8x32_a16(blk + qs_off);
            const aie::vector<uint8_t, 32> qh_v  = xdna_load_u8x32_a16(blk + 16);
            const aie::vector<uint8_t, 32> lo_u8 = xdna_and_u8(qv, 0x0F);
            const aie::vector<uint8_t, 32> hi_u8 = xdna_and_u8(qv, 0xF0);
            const aie::vector<uint8_t, 32> h1_u8 = xdna_and_u8(qh_v, u1);
            const aie::vector<uint8_t, 32> h2_u8 = xdna_and_u8(qh_v, u2);

            for (int hh = 0; hh < 2; ++hh) {
                const aie::vector<float, 16> lo_f = xdna_u8_vec_to_f32<16>(lo_u8.template extract<16>(hh));
                const aie::vector<float, 16> hi_f = xdna_u8_vec_to_f32<16>(hi_u8.template extract<16>(hh));
                const aie::vector<float, 16> h1_f = xdna_u8_vec_to_f32<16>(h1_u8.template extract<16>(hh));
                const aie::vector<float, 16> h2_f = xdna_u8_vec_to_f32<16>(h2_u8.template extract<16>(hh));

                // q = nibble + 16 * bit5  (exact small integers in fp32)
                const aie::vector<float, 16> q1 = xdna_vec_fma_f32<16>(h1_f, s1, lo_f);
                const aie::vector<float, 16> q2 = xdna_vec_fma_f32<16>(h2_f, s2, xdna_vec_mul_f32<16>(hi_f, 0.0625f));

                aie::store_v(&rows_bf16[j][ 0 + hh * 16], xdna_vec_fma_bf16<16>(q1, d1, -m1));
                aie::store_v(&rows_bf16[j][32 + hh * 16], xdna_vec_fma_bf16<16>(q2, d2, -m2));
            }
        }
        xdna_transpose_store_8x64_to_64x32(rows_bf16, B_out_64x32, n_blk);
    }
}

void xgemm_q5k_core_64x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q5k, int32_t k_sub, float * XDNA_RESTRICT C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q5k_subblock_32x64_bf16(B_q5k, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE>(A, B_tile, C);
}

void xgemm_q5k_core_32x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q5k, int32_t k_sub, float * XDNA_RESTRICT C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q5k_subblock_32x64_bf16(B_q5k, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE_S>(A, B_tile, C);
}

} // extern "C"
