// NOTE (silicon, M3): Q8_0/Q4_0 blocks (34 B / 18 B) are not 4-byte-granular for ShimDMA and use
// unaligned vector loads that proved unreliable on real AIE2P (see aie2p_common.h
// xdna_load_u8x32_a16). They compile and are host-verified but have NO IRON generator yet (K3x, M4).
// ============================================================================
// ggml-xdna AIE2P Native GGUF Q8_0 & Q4_0 Dequantizers + Fused GEMM
// (deq_q80_q40.cc)
// ============================================================================
// Matches llama.cpp `ggml-quants.c:dequantize_row_q8_0` & `dequantize_row_q4_0`:
//
// 1. `block_q8_0` (34 bytes / 32 weights; 2 blocks = 68 bytes per 64-K row):
//      offset 0.. 1: fp16 d
//      offset 2..33: int8_t qs[32]
//      w[b*32 + j] = qs[j] * d
//    32 rows * 68 B = 2176 B (exact multiple of 64 B).
//
// 2. `block_q4_0` (18 bytes / 32 weights; 2 blocks = 36 bytes per 64-K row):
//      offset 0.. 1: fp16 d
//      offset 2..17: uint8_t qs[16]
//      w[b*32 + j]      = ((qs[j] & 0x0F) - 8) * d   (j = 0..15)
//      w[b*32 + 16 + j] = ((qs[j] >>   4) - 8) * d   (j = 0..15)
//    32 rows * 36 B = 1152 B (exact multiple of 64 B).
//
// Output `B_out_64x32` is transposed BF16 `[K=64, N=32]` (4 KB L1 scratch).
// ============================================================================

#include "aie2p_common.h"

extern "C" {

// Dequantize `32 rows x 2 block_q8_0` (2176 bytes -> 32x64 weights) into
// transposed BF16 `B_out_64x32[k * 32 + n]`.
void deq_q80_tile_32x64_bf16(
    const uint8_t * XDNA_RESTRICT B_q80,
    bfloat16 * XDNA_RESTRICT      B_out_64x32) {
    xdna_set_rne();
    constexpr int ROW_BYTES = 2 * XDNA_Q80_BLOCK_BYTES; // 68 B
    alignas(32) bfloat16 rows_bf16[8][64];

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * row_ptr = B_q80 + n * ROW_BYTES;

            for (int b = 0; b < 2; ++b) {
                const uint8_t * blk = row_ptr + b * XDNA_Q80_BLOCK_BYTES;
                const float d = xdna_fp16_to_fp32(xdna_load_u16_unaligned(blk + 0));
                const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);

                const aie::vector<int8_t, 16> q0 = aie::load_unaligned_v<16>(qs + 0);
                const aie::vector<int8_t, 16> q1 = aie::load_unaligned_v<16>(qs + 16);

                const aie::vector<float, 16> f0 = xdna_i8_vec_to_f32<16>(q0);
                const aie::vector<float, 16> f1 = xdna_i8_vec_to_f32<16>(q1);

                aie::store_v(&rows_bf16[j][b * 32 +  0], xdna_vec_mul_bf16<16>(f0, d));
                aie::store_v(&rows_bf16[j][b * 32 + 16], xdna_vec_mul_bf16<16>(f1, d));
            }
        }

        xdna_transpose_store_8x64_to_64x32(rows_bf16, B_out_64x32, n_blk);
    }
}

// Dequantize `32 rows x 2 block_q4_0` (1152 bytes -> 32x64 weights) into
// transposed BF16 `B_out_64x32[k * 32 + n]`.
void deq_q40_tile_32x64_bf16(
    const uint8_t * XDNA_RESTRICT B_q40,
    bfloat16 * XDNA_RESTRICT      B_out_64x32) {
    xdna_set_rne();
    constexpr int ROW_BYTES = 2 * XDNA_Q40_BLOCK_BYTES; // 36 B
    const aie::vector<float, 16> bias8 = aie::broadcast<float, 16>(8.0f);
    const aie::vector<float, 16> neg8  = aie::broadcast<float, 16>(-8.0f);
    alignas(32) bfloat16 rows_bf16[8][64];

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * row_ptr = B_q40 + n * ROW_BYTES;

            for (int b = 0; b < 2; ++b) {
                const uint8_t * blk = row_ptr + b * XDNA_Q40_BLOCK_BYTES;
                const float d = xdna_fp16_to_fp32(xdna_load_u16_unaligned(blk + 0));

                const aie::vector<uint8_t, 16> qv = aie::load_unaligned_v<16>(blk + 2);
                // 128-bit u8 AND is not legalized by Peano aie2p: widen to 256 bits first.
                aie::vector<uint8_t, 32> qv32;
                qv32.insert(0, qv);
                qv32.insert(1, qv);
                const aie::vector<float, 16> lo_f = xdna_u8_vec_to_f32<16>(
                    xdna_and_u8(qv32, 0x0F).template extract<16>(0));
                const aie::vector<float, 16> hi_f = xdna_u8_vec_to_f32<16>(
                    xdna_and_u8(qv32, 0xF0).template extract<16>(0));

                // Exact integer in [-8, +7] before multiplying by d:
                //   x0 = (q & 0x0F) - 8
                //   x1 = 0.0625 * (q & 0xF0) - 8 == (q >> 4) - 8
                const aie::vector<float, 16> x0_f = aie::sub(lo_f, bias8);
                const aie::vector<float, 16> x1_f = xdna_vec_fma_f32<16>(hi_f, 0.0625f, neg8);

                aie::store_v(&rows_bf16[j][b * 32 +  0], xdna_vec_mul_bf16<16>(x0_f, d));
                aie::store_v(&rows_bf16[j][b * 32 + 16], xdna_vec_mul_bf16<16>(x1_f, d));
            }
        }

        xdna_transpose_store_8x64_to_64x32(rows_bf16, B_out_64x32, n_blk);
    }
}

// Fused Q8_0 dequant + BF16 GEMM core tiles (M=64 and M=32, K=64, N=32)
void xgemm_q80_core_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q80,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q80_tile_32x64_bf16(B_q80, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE>(A, B_tile, C);
}

void xgemm_q80_core_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q80,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q80_tile_32x64_bf16(B_q80, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE_S>(A, B_tile, C);
}

// Fused Q4_0 dequant + BF16 GEMM core tiles (M=64 and M=32, K=64, N=32)
void xgemm_q40_core_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q40,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q40_tile_32x64_bf16(B_q40, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE>(A, B_tile, C);
}

void xgemm_q40_core_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q40,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q40_tile_32x64_bf16(B_q40, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE_S>(A, B_tile, C);
}

} // extern "C"
