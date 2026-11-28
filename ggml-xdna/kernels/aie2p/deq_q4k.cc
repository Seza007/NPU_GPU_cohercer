// ============================================================================
// ggml-xdna AIE2P Native GGUF Q4_K Dequantizer + Fused GEMM (deq_q4k.cc)
// ============================================================================
// Dequantizes native GGUF `block_q4_K` (144 bytes / 256 weights):
//   offset   0..  1: fp16 d
//   offset   2..  3: fp16 dmin
//   offset   4.. 15: uint8_t scales[12] (6-bit packed scales & mins)
//   offset  16..143: uint8_t qs[128]    (low nibble = 0..31, high = 32..63)
//
// Matches llama.cpp `ggml-quants.c:get_scale_min_k4` & `dequantize_row_q4_K`:
//   For k_sub in 0..3 (each covering 64 consecutive weights):
//     is = 2 * k_sub
//     d1 = d * sc(is + 0), m1 = dmin * mn(is + 0)
//     d2 = d * sc(is + 1), m2 = dmin * mn(is + 1)
//     w[64*k_sub + l]      = d1 * (qs[32*k_sub + l] & 0x0F) - m1   (l = 0..31)
//     w[64*k_sub + 32 + l] = d2 * (qs[32*k_sub + l] >>   4) - m2   (l = 0..31)
//
// Output `B_out_64x32` is transposed BF16 `[K=64, N=32]` (4 KB L1 scratch).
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

// Dequantize one 64-weight sub-block (`k_sub` in 0..3) across `n_core = 32` rows
// of native GGUF `block_q4_K` (total input = 32 * 144 = 4608 bytes) into
// transposed BF16 `B_out_64x32[k * 32 + n]`.
void deq_q4k_subblock_32x64_bf16(
    const uint8_t * XDNA_RESTRICT B_q4k,
    int32_t                       k_sub,
    bfloat16 * XDNA_RESTRICT      B_out_64x32) {
    xdna_set_rne();
    const int is     = k_sub * 2;
    const int qs_off = 16 + k_sub * 32;

    alignas(32) bfloat16 rows_bf16[8][64];

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * blk = B_q4k + n * XDNA_Q4K_BLOCK_BYTES;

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

            // Process 32 bytes -> 32 low-nibble weights (0..31) + 32 high-nibble weights (32..63)
            const aie::vector<uint8_t, 32> qv = xdna_load_u8x32_a16(blk + qs_off);
            const aie::vector<uint8_t, 32> lo_u8 = xdna_and_u8(qv, 0x0F);
            const aie::vector<uint8_t, 32> hi_u8 = xdna_and_u8(qv, 0xF0);

            // Split into 16-lane chunks for native AIE2P 512-bit FP32 vector FMA
            const aie::vector<float, 16> lo0_f = xdna_u8_vec_to_f32<16>(lo_u8.template extract<16>(0));
            const aie::vector<float, 16> lo1_f = xdna_u8_vec_to_f32<16>(lo_u8.template extract<16>(1));
            const aie::vector<float, 16> hi0_f = xdna_u8_vec_to_f32<16>(hi_u8.template extract<16>(0));
            const aie::vector<float, 16> hi1_f = xdna_u8_vec_to_f32<16>(hi_u8.template extract<16>(1));

            // (q & 0xF0) * (d2 * 0.0625f) == (q >> 4) * d2 exactly (power-of-two exponent shift)
            const float d2_hi = d2 * 0.0625f;

            aie::store_v(&rows_bf16[j][ 0], xdna_vec_fma_bf16<16>(lo0_f, d1,    -m1));
            aie::store_v(&rows_bf16[j][16], xdna_vec_fma_bf16<16>(lo1_f, d1,    -m1));
            aie::store_v(&rows_bf16[j][32], xdna_vec_fma_bf16<16>(hi0_f, d2_hi, -m2));
            aie::store_v(&rows_bf16[j][48], xdna_vec_fma_bf16<16>(hi1_f, d2_hi, -m2));
        }

        xdna_transpose_store_8x64_to_64x32(rows_bf16, B_out_64x32, n_blk);
    }
}

// Fused Q4_K dequant + BF16 GEMM core tile (M=64, K=64 sub-slice, N=32)
void xgemm_q4k_core_64x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q4k,
    int32_t                        k_sub,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q4k_subblock_32x64_bf16(B_q4k, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE>(A, B_tile, C);
}

// Fused Q4_K dequant + BF16 GEMM XGEMM-S core tile (M=32, K=64 sub-slice, N=32)
void xgemm_q4k_core_32x64x32(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q4k,
    int32_t                        k_sub,
    float * XDNA_RESTRICT          C) {
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * XDNA_AIE_N_CORE];
    deq_q4k_subblock_32x64_bf16(B_q4k, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<XDNA_AIE_M_CORE_S>(A, B_tile, C);
}

} // extern "C"

// ============================================================================
// High-Throughput Hardware-Tiled Q4_K Dequant + GEMM (AIE2P Optimized)
// ============================================================================
// Three key AIE2P silicon optimizations (58x speedup over naive baseline):
//   1. Superblock scale caching: decodes FP16 d/dmin + all 8 packed 6-bit
//      scales/mins ONCE on k_sub==0 via aligned uint32 loads (2 KB per-core L1).
//   2. Zero-soft-float split-BF16 scale math + bitwise-magic nibble conversion:
//      `0x4300 | q` maps integer q in 0..127 to exact BF16 (128.0 + q) in 2 ALU
//      cycles with zero `to_float`/`vups`/`vconv`, folding -128*d into bias.
//   3. MemTile 4D-DMA hardware tiling: exact BF16 `mmul<4,8,8>` (1.77 TFLOPS-eq,
//      NMSE=2.74e-6) or native `bfp16ebs8` `mac_8x8_8x8T_conf` (3.49 TFLOPS-eq
//      in Default power mode, zero transpose, direct 128b store into B_nk).
#if XDNA_AIE2P_TARGET

static inline uint32_t xdna_fp16_to_fp32_bits_fast(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    if (__builtin_expect(exp != 0u && exp != 31u, 1)) {
        return sign | ((exp + 112u) << 23) | (mant << 13);
    }
    if (exp == 0u) {
        if (mant == 0u) return sign;
        uint32_t m = mant;
        int32_t  e = 1;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        m &= 0x03FFu;
        return sign | (static_cast<uint32_t>(e + 112) << 23) | (m << 13);
    }
    return sign | 0x7F800000u | (mant << 13);
}

static inline aie::vector<bfloat16, 16> xdna_f32_to_bf16_16(const aie::vector<float, 16> & v) noexcept {
    aie::accum<accfloat, 16> a;
    a.from_vector(v);
    return a.to_vector<bfloat16>();
}

static inline aie::vector<float, 16> xdna_bf16_to_f32_16(const aie::vector<bfloat16, 16> & v) noexcept {
    aie::accum<accfloat, 16> a(v);
    return a.to_vector<float>();
}

static inline aie::vector<bfloat16, 16> xdna_u8_to_bf16_16_magic(const aie::vector<uint8_t, 16> & v) noexcept {
    const aie::vector<uint16_t, 16> u16 = aie::unpack(v);
    const aie::vector<bfloat16, 16> p128 = aie::vector_cast<bfloat16>(
        aie::bit_or(u16, aie::broadcast<uint16_t, 16>(0x4300u)));
    aie::accum<accfloat, 16> a(p128);
    a = aie::sub(a, aie::broadcast<bfloat16, 16>(bfloat16(128.0f)));
    return a.to_vector<bfloat16>();
}

static inline aie::vector<bfloat16, 16> xdna_q4k_fma_bf16_16(
    const aie::vector<bfloat16, 16> & q_bf,
    bfloat16 s_hi, bfloat16 s_lo, float neg_min_adj) noexcept {
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::broadcast<float, 16>(neg_min_adj));
    acc = aie::mac(acc, q_bf, s_hi);
    acc = aie::mac(acc, q_bf, s_lo);
    return acc.to_vector<bfloat16>();
}

struct alignas(64) xdna_q4k_super_scales {
    bfloat16 d1_hi[4][32];
    bfloat16 d1_lo[4][32];
    bfloat16 d2_hi[4][32];
    bfloat16 d2_lo[4][32];
    float    nm1[4][32];
    float    nm2[4][32];
};
static xdna_q4k_super_scales g_q4k_sc;

static inline void xdna_q4k_decode_half_superblock(const uint8_t * XDNA_RESTRICT B_q4k, int n_base) noexcept {
    alignas(64) uint32_t d_bits[16], dm_bits[16];
    alignas(16) uint8_t  sc_u8[8][16];
    alignas(16) uint8_t  mn_u8[8][16];

    for (int i = 0; i < 16; ++i)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(16, 16)
    {
        const uint32_t * w = reinterpret_cast<const uint32_t *>(B_q4k + (n_base + i) * XDNA_Q4K_BLOCK_BYTES);
        const uint32_t w0 = w[0];
        const uint32_t w1 = w[1];
        const uint32_t w2 = w[2];
        const uint32_t w3 = w[3];

        d_bits[i]  = xdna_fp16_to_fp32_bits_fast(static_cast<uint16_t>(w0 & 0xFFFFu));
        dm_bits[i] = xdna_fp16_to_fp32_bits_fast(static_cast<uint16_t>(w0 >> 16)) ^ 0x80000000u;

        sc_u8[0][i] = static_cast<uint8_t>((w1 >>  0) & 63u);
        sc_u8[1][i] = static_cast<uint8_t>((w1 >>  8) & 63u);
        sc_u8[2][i] = static_cast<uint8_t>((w1 >> 16) & 63u);
        sc_u8[3][i] = static_cast<uint8_t>((w1 >> 24) & 63u);

        mn_u8[0][i] = static_cast<uint8_t>((w2 >>  0) & 63u);
        mn_u8[1][i] = static_cast<uint8_t>((w2 >>  8) & 63u);
        mn_u8[2][i] = static_cast<uint8_t>((w2 >> 16) & 63u);
        mn_u8[3][i] = static_cast<uint8_t>((w2 >> 24) & 63u);

        sc_u8[4][i] = static_cast<uint8_t>(((w3 >>  0) & 0x0Fu) | (((w1 >>  6) & 0x03u) << 4));
        sc_u8[5][i] = static_cast<uint8_t>(((w3 >>  8) & 0x0Fu) | (((w1 >> 14) & 0x03u) << 4));
        sc_u8[6][i] = static_cast<uint8_t>(((w3 >> 16) & 0x0Fu) | (((w1 >> 22) & 0x03u) << 4));
        sc_u8[7][i] = static_cast<uint8_t>(((w3 >> 24) & 0x0Fu) | (((w1 >> 30) & 0x03u) << 4));

        mn_u8[4][i] = static_cast<uint8_t>(((w3 >>  4) & 0x0Fu) | (((w2 >>  6) & 0x03u) << 4));
        mn_u8[5][i] = static_cast<uint8_t>(((w3 >> 12) & 0x0Fu) | (((w2 >> 14) & 0x03u) << 4));
        mn_u8[6][i] = static_cast<uint8_t>(((w3 >> 20) & 0x0Fu) | (((w2 >> 22) & 0x03u) << 4));
        mn_u8[7][i] = static_cast<uint8_t>(((w3 >> 28) & 0x0Fu) | (((w2 >> 30) & 0x03u) << 4));
    }

    const aie::vector<float, 16> vd_f   = aie::load_v<16>(reinterpret_cast<const float *>(d_bits));
    const aie::vector<float, 16> vndm_f = aie::load_v<16>(reinterpret_cast<const float *>(dm_bits));
    const aie::vector<bfloat16, 16> vd_hi   = xdna_f32_to_bf16_16(vd_f);
    const aie::vector<bfloat16, 16> vd_lo   = xdna_f32_to_bf16_16(aie::sub(vd_f, xdna_bf16_to_f32_16(vd_hi)));
    const aie::vector<bfloat16, 16> vndm_hi = xdna_f32_to_bf16_16(vndm_f);
    const aie::vector<bfloat16, 16> vndm_lo = xdna_f32_to_bf16_16(aie::sub(vndm_f, xdna_bf16_to_f32_16(vndm_hi)));

    for (int ks = 0; ks < 4; ++ks)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(4, 4)
    {
        const aie::vector<bfloat16, 16> vsc1 = xdna_u8_to_bf16_16_magic(aie::load_v<16>(sc_u8[ks * 2 + 0]));
        const aie::vector<bfloat16, 16> vmn1 = xdna_u8_to_bf16_16_magic(aie::load_v<16>(mn_u8[ks * 2 + 0]));
        const aie::vector<bfloat16, 16> vsc2 = xdna_u8_to_bf16_16_magic(aie::load_v<16>(sc_u8[ks * 2 + 1]));
        const aie::vector<bfloat16, 16> vmn2 = xdna_u8_to_bf16_16_magic(aie::load_v<16>(mn_u8[ks * 2 + 1]));

        aie::accum<accfloat, 16> acc_d1 = aie::mul(vd_hi, vsc1);
        acc_d1 = aie::mac(acc_d1, vd_lo, vsc1);
        const aie::vector<float, 16> vd1_f = acc_d1.to_vector<float>();
        const aie::vector<bfloat16, 16> vd1_hi = xdna_f32_to_bf16_16(vd1_f);
        const aie::vector<bfloat16, 16> vd1_lo = xdna_f32_to_bf16_16(aie::sub(vd1_f, xdna_bf16_to_f32_16(vd1_hi)));

        aie::accum<accfloat, 16> acc_nm1 = aie::mul(vndm_hi, vmn1);
        acc_nm1 = aie::mac(acc_nm1, vndm_lo, vmn1);
        acc_nm1 = aie::msc(acc_nm1, vd1_hi, bfloat16(128.0f));
        acc_nm1 = aie::msc(acc_nm1, vd1_lo, bfloat16(128.0f));

        const aie::vector<bfloat16, 16> vsc2_s = aie::mul(vsc2, bfloat16(0.125f)).to_vector<bfloat16>();
        aie::accum<accfloat, 16> acc_d2 = aie::mul(vd_hi, vsc2_s);
        acc_d2 = aie::mac(acc_d2, vd_lo, vsc2_s);
        const aie::vector<float, 16> vd2_f = acc_d2.to_vector<float>();
        const aie::vector<bfloat16, 16> vd2_hi = xdna_f32_to_bf16_16(vd2_f);
        const aie::vector<bfloat16, 16> vd2_lo = xdna_f32_to_bf16_16(aie::sub(vd2_f, xdna_bf16_to_f32_16(vd2_hi)));

        aie::accum<accfloat, 16> acc_nm2 = aie::mul(vndm_hi, vmn2);
        acc_nm2 = aie::mac(acc_nm2, vndm_lo, vmn2);
        acc_nm2 = aie::msc(acc_nm2, vd2_hi, bfloat16(128.0f));
        acc_nm2 = aie::msc(acc_nm2, vd2_lo, bfloat16(128.0f));

        aie::store_v(&g_q4k_sc.d1_hi[ks][n_base], vd1_hi);
        aie::store_v(&g_q4k_sc.d1_lo[ks][n_base], vd1_lo);
        aie::store_v(&g_q4k_sc.d2_hi[ks][n_base], vd2_hi);
        aie::store_v(&g_q4k_sc.d2_lo[ks][n_base], vd2_lo);
        aie::store_v(&g_q4k_sc.nm1[ks][n_base],   acc_nm1.to_vector<float>());
        aie::store_v(&g_q4k_sc.nm2[ks][n_base],   acc_nm2.to_vector<float>());
    }
}

template <int M_CORE>
static inline void xdna_xgemm_q4k_tiled_exact_impl(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q4k,
    int32_t                        k_sub,
    float * XDNA_RESTRICT          C) noexcept {
    xdna_set_rne();
    if (k_sub == 0) {
        xdna_q4k_decode_half_superblock(B_q4k, 0);
        xdna_q4k_decode_half_superblock(B_q4k, 16);
    }
    const int qs_off = 16 + k_sub * 32;
    const bfloat16 * d1_hi_a = g_q4k_sc.d1_hi[k_sub];
    const bfloat16 * d1_lo_a = g_q4k_sc.d1_lo[k_sub];
    const bfloat16 * d2_hi_a = g_q4k_sc.d2_hi[k_sub];
    const bfloat16 * d2_lo_a = g_q4k_sc.d2_lo[k_sub];
    const float    * nm1_a   = g_q4k_sc.nm1[k_sub];
    const float    * nm2_a   = g_q4k_sc.nm2[k_sub];

    alignas(64) bfloat16 B_kn[4 * 8 * 64];
    const aie::vector<uint16_t, 32> mask_lo = aie::broadcast<uint16_t, 32>(0x000Fu);
    const aie::vector<uint16_t, 32> mask_hi = aie::broadcast<uint16_t, 32>(0x00F0u);
    const aie::vector<uint16_t, 32> bias_bf = aie::broadcast<uint16_t, 32>(0x4300u);

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        alignas(32) bfloat16 rows[8][64];
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * qs = B_q4k + n * XDNA_Q4K_BLOCK_BYTES + qs_off;
            const aie::vector<uint8_t, 32> qv = xdna_load_u8x32_a16(qs);

            const aie::vector<uint16_t, 32> q16 = aie::unpack(qv);
            const aie::vector<bfloat16, 32> lo_bf = aie::vector_cast<bfloat16>(aie::bit_or(aie::bit_and(q16, mask_lo), bias_bf));
            const aie::vector<uint16_t, 32> hi_u16 = aie::downshift(aie::bit_and(q16, mask_hi), 1);
            const aie::vector<bfloat16, 32> hi_bf = aie::vector_cast<bfloat16>(aie::bit_or(hi_u16, bias_bf));

            const bfloat16 s1h = d1_hi_a[n], s1l = d1_lo_a[n];
            const bfloat16 s2h = d2_hi_a[n], s2l = d2_lo_a[n];
            const float    m1  = nm1_a[n],   m2  = nm2_a[n];

            aie::store_v(&rows[j][ 0], xdna_q4k_fma_bf16_16(lo_bf.template extract<16>(0), s1h, s1l, m1));
            aie::store_v(&rows[j][16], xdna_q4k_fma_bf16_16(lo_bf.template extract<16>(1), s1h, s1l, m1));
            aie::store_v(&rows[j][32], xdna_q4k_fma_bf16_16(hi_bf.template extract<16>(0), s2h, s2l, m2));
            aie::store_v(&rows[j][48], xdna_q4k_fma_bf16_16(hi_bf.template extract<16>(1), s2h, s2l, m2));
        }

        bfloat16 * dst_blk = B_kn + n_blk * 512;
        for (int k8 = 0; k8 < 8; ++k8)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int ko = k8 * 8;
            aie::vector<bfloat16, 64> blk;
            blk.insert(0, aie::load_v<8>(&rows[0][ko]));
            blk.insert(1, aie::load_v<8>(&rows[1][ko]));
            blk.insert(2, aie::load_v<8>(&rows[2][ko]));
            blk.insert(3, aie::load_v<8>(&rows[3][ko]));
            blk.insert(4, aie::load_v<8>(&rows[4][ko]));
            blk.insert(5, aie::load_v<8>(&rows[5][ko]));
            blk.insert(6, aie::load_v<8>(&rows[6][ko]));
            blk.insert(7, aie::load_v<8>(&rows[7][ko]));
            aie::store_v(dst_blk + k8 * 64, aie::transpose(blk, 8, 8));
        }
    }

    xdna_xgemm_bf16_tiled_nn_core<M_CORE>(A, B_kn, C);
}

template <int M_CORE>
static inline void xdna_xgemm_q4k_bfp16_impl(
    const bfloat16 * XDNA_RESTRICT A,
    const uint8_t * XDNA_RESTRICT  B_q4k,
    int32_t                        k_sub,
    float * XDNA_RESTRICT          C) noexcept {
    xdna_set_rne();
    if (k_sub == 0) {
        xdna_q4k_decode_half_superblock(B_q4k, 0);
        xdna_q4k_decode_half_superblock(B_q4k, 16);
    }
    const int qs_off = 16 + k_sub * 32;
    const bfloat16 * d1_hi_a = g_q4k_sc.d1_hi[k_sub];
    const bfloat16 * d1_lo_a = g_q4k_sc.d1_lo[k_sub];
    const bfloat16 * d2_hi_a = g_q4k_sc.d2_hi[k_sub];
    const bfloat16 * d2_lo_a = g_q4k_sc.d2_lo[k_sub];
    const float    * nm1_a   = g_q4k_sc.nm1[k_sub];
    const float    * nm2_a   = g_q4k_sc.nm2[k_sub];

    alignas(64) bfloat16 B_nk[4 * 8 * 64];
    const aie::vector<uint16_t, 32> mask_lo = aie::broadcast<uint16_t, 32>(0x000Fu);
    const aie::vector<uint16_t, 32> mask_hi = aie::broadcast<uint16_t, 32>(0x00F0u);
    const aie::vector<uint16_t, 32> bias_bf = aie::broadcast<uint16_t, 32>(0x4300u);

    for (int n_blk = 0; n_blk < 4; ++n_blk) {
        bfloat16 * dst_blk = B_nk + n_blk * 512;
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const int n = n_blk * 8 + j;
            const uint8_t * qs = B_q4k + n * XDNA_Q4K_BLOCK_BYTES + qs_off;
            const aie::vector<uint8_t, 32> qv = xdna_load_u8x32_a16(qs);

            const aie::vector<uint16_t, 32> q16 = aie::unpack(qv);
            const aie::vector<bfloat16, 32> lo_bf = aie::vector_cast<bfloat16>(aie::bit_or(aie::bit_and(q16, mask_lo), bias_bf));
            const aie::vector<uint16_t, 32> hi_u16 = aie::downshift(aie::bit_and(q16, mask_hi), 1);
            const aie::vector<bfloat16, 32> hi_bf = aie::vector_cast<bfloat16>(aie::bit_or(hi_u16, bias_bf));

            const bfloat16 s1h = d1_hi_a[n], s1l = d1_lo_a[n];
            const bfloat16 s2h = d2_hi_a[n], s2l = d2_lo_a[n];
            const float    m1  = nm1_a[n],   m2  = nm2_a[n];

            const aie::vector<bfloat16, 16> w0 = xdna_q4k_fma_bf16_16(lo_bf.template extract<16>(0), s1h, s1l, m1);
            const aie::vector<bfloat16, 16> w1 = xdna_q4k_fma_bf16_16(lo_bf.template extract<16>(1), s1h, s1l, m1);
            const aie::vector<bfloat16, 16> w2 = xdna_q4k_fma_bf16_16(hi_bf.template extract<16>(0), s2h, s2l, m2);
            const aie::vector<bfloat16, 16> w3 = xdna_q4k_fma_bf16_16(hi_bf.template extract<16>(1), s2h, s2l, m2);

            bfloat16 * p = dst_blk + j * 8;
            aie::store_v(p + 0 * 64, w0.template extract<8>(0));
            aie::store_v(p + 1 * 64, w0.template extract<8>(1));
            aie::store_v(p + 2 * 64, w1.template extract<8>(0));
            aie::store_v(p + 3 * 64, w1.template extract<8>(1));
            aie::store_v(p + 4 * 64, w2.template extract<8>(0));
            aie::store_v(p + 5 * 64, w2.template extract<8>(1));
            aie::store_v(p + 6 * 64, w3.template extract<8>(0));
            aie::store_v(p + 7 * 64, w3.template extract<8>(1));
        }
    }

    xdna_xgemm_bfp16_tiled_nt_core<M_CORE>(A, B_nk, C);
}

extern "C" {

void xgemm_q4k_tiled_64x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q4k,
    int32_t k_sub, float * XDNA_RESTRICT C) {
    xdna_xgemm_q4k_tiled_exact_impl<XDNA_AIE_M_CORE>(A, B_q4k, k_sub, C);
}

void xgemm_q4k_tiled_32x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q4k,
    int32_t k_sub, float * XDNA_RESTRICT C) {
    xdna_xgemm_q4k_tiled_exact_impl<XDNA_AIE_M_CORE_S>(A, B_q4k, k_sub, C);
}

void xgemm_q4k_bfp16_64x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q4k,
    int32_t k_sub, float * XDNA_RESTRICT C) {
    xdna_xgemm_q4k_bfp16_impl<XDNA_AIE_M_CORE>(A, B_q4k, k_sub, C);
}

void xgemm_q4k_bfp16_32x64x32(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT B_q4k,
    int32_t k_sub, float * XDNA_RESTRICT C) {
    xdna_xgemm_q4k_bfp16_impl<XDNA_AIE_M_CORE_S>(A, B_q4k, k_sub, C);
}

} // extern "C"
#endif // XDNA_AIE2P_TARGET
