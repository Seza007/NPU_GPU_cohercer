// ============================================================================
// ggml-xdna AIE2P BF16 GEMM Microkernel (mm_bf16.cc)
// ============================================================================
// Computes C[M_core, 32] += A[M_core, 64] * B[32, 64]^T using an 8x4 (M=64) or
// 4x4 (M=32) grid of aie::mmul<8, 8, 8, bfloat16, bfloat16, accfloat> blocks
// over k = 0..64 step 8, accumulating in FP32.
//
// Layout matches GGML MUL_MAT convention:
//   - A (staged activations): [M_core, 64] row-major bfloat16
//   - B (native weights):     [32, 64] row-major bfloat16 (N rows x K cols)
//   - C (accumulated output): [M_core, 32] row-major float
// ============================================================================

#include "aie2p_common.h"

extern "C" {

void zero_f32_64x32(float * XDNA_RESTRICT C) {
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (int i = 0; i < (XDNA_AIE_M_CORE * XDNA_AIE_N_CORE) / 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(128, 128)
    {
        aie::store_v(C + i * 16, z);
    }
}

void zero_f32_32x32(float * XDNA_RESTRICT C) {
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (int i = 0; i < (XDNA_AIE_M_CORE_S * XDNA_AIE_N_CORE) / 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(64, 64)
    {
        aie::store_v(C + i * 16, z);
    }
}

void add_f32_64x32(float * XDNA_RESTRICT C_dst, const float * XDNA_RESTRICT C_src) {
    for (int i = 0; i < (XDNA_AIE_M_CORE * XDNA_AIE_N_CORE) / 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(128, 128)
    {
        const aie::vector<float, 16> a = aie::load_v<16>(C_dst + i * 16);
        const aie::vector<float, 16> b = aie::load_v<16>(C_src + i * 16);
        aie::store_v(C_dst + i * 16, aie::add(a, b));
    }
}

void add_f32_32x32(float * XDNA_RESTRICT C_dst, const float * XDNA_RESTRICT C_src) {
    for (int i = 0; i < (XDNA_AIE_M_CORE_S * XDNA_AIE_N_CORE) / 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(64, 64)
    {
        const aie::vector<float, 16> a = aie::load_v<16>(C_dst + i * 16);
        const aie::vector<float, 16> b = aie::load_v<16>(C_src + i * 16);
        aie::store_v(C_dst + i * 16, aie::add(a, b));
    }
}

// Primary XGEMM-L tile: M=64, K=64, N=32, B in GGML native [N=32, K=64] layout
void xgemm_bf16_core_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bf16_nt_core<XDNA_AIE_M_CORE>(A, B, C);
}

// XGEMM-S tile: M=32, K=64, N=32, B in GGML native [N=32, K=64] layout
void xgemm_bf16_core_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bf16_nt_core<XDNA_AIE_M_CORE_S>(A, B, C);
}

// ---------------------------------------------------------------------------
// accumulate_c support (K > 4096 APR outer chunks, plan R-5 / review 2.3 #3):
// the tile accumulator is initialised from a partial FP32 C produced by the
// previous K-chunk instead of being zeroed. `accumulate_c != 0` loads C_in;
// `accumulate_c == 0` is bit-identical to zero_f32_*.
// ---------------------------------------------------------------------------
static inline void xdna_init_c(float * XDNA_RESTRICT C, const float * XDNA_RESTRICT C_in,
                               int32_t accumulate_c, int n16) noexcept {
    if (accumulate_c != 0) {
        for (int i = 0; i < n16; ++i)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(64, 128)
        {
            aie::store_v(C + i * 16, aie::load_v<16>(C_in + i * 16));
        }
    } else {
        const aie::vector<float, 16> z = aie::zeros<float, 16>();
        for (int i = 0; i < n16; ++i)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(64, 128)
        {
            aie::store_v(C + i * 16, z);
        }
    }
}

void init_c_f32_64x32(float * XDNA_RESTRICT C, const float * XDNA_RESTRICT C_in, int32_t accumulate_c) {
    xdna_init_c(C, C_in, accumulate_c, (XDNA_AIE_M_CORE * XDNA_AIE_N_CORE) / 16);
}

void init_c_f32_32x32(float * XDNA_RESTRICT C, const float * XDNA_RESTRICT C_in, int32_t accumulate_c) {
    xdna_init_c(C, C_in, accumulate_c, (XDNA_AIE_M_CORE_S * XDNA_AIE_N_CORE) / 16);
}

// Fused accumulate variants: C = (accumulate_c ? C_in : 0) + A * B^T
void xgemm_bf16_core_64x64x32_acc(
    const bfloat16 * XDNA_RESTRICT A, const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT C, const float * XDNA_RESTRICT C_in, int32_t accumulate_c, int32_t first_k) {
    if (first_k != 0) {
        init_c_f32_64x32(C, C_in, accumulate_c);
    }
    xdna_xgemm_bf16_nt_core<XDNA_AIE_M_CORE>(A, B, C);
}

void xgemm_bf16_core_32x64x32_acc(
    const bfloat16 * XDNA_RESTRICT A, const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT C, const float * XDNA_RESTRICT C_in, int32_t accumulate_c, int32_t first_k) {
    if (first_k != 0) {
        init_c_f32_32x32(C, C_in, accumulate_c);
    }
    xdna_xgemm_bf16_nt_core<XDNA_AIE_M_CORE_S>(A, B, C);
}

// Pre-transposed B variant: M=64, K=64, N=32, B_T in [K=64, N=32] layout
void xgemm_bf16_core_64x64x32_bt(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B_T,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE>(A, B_T, C);
}

// Hardware-DMA-tiled exact BF16 (A: 4x8 tiled, B: 8x8 tiled NT, C: 4x8 tiled)
void xgemm_bf16_tiled_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bf16_tiled_nt_core<XDNA_AIE_M_CORE>(A, B, C);
}

void xgemm_bf16_tiled_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bf16_tiled_nt_core<XDNA_AIE_M_CORE_S>(A, B, C);
}

// Hardware-DMA-tiled native AIE2P BFP16 (A/B/C: 8x8 tiled, zero transpose, 512 MACs/cycle)
void xgemm_bfp16_tiled_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bfp16_tiled_nt_core<XDNA_AIE_M_CORE>(A, B, C);
}

void xgemm_bfp16_tiled_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B,
    float * XDNA_RESTRICT          C) {
    xdna_xgemm_bfp16_tiled_nt_core<XDNA_AIE_M_CORE_S>(A, B, C);
}

} // extern "C"
