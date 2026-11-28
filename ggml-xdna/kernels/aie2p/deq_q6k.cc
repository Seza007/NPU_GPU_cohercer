// ============================================================================
// ggml-xdna AIE2P Native GGUF Q6_K Dequantizer + Fused GEMM (deq_q6k.cc)
// ============================================================================
// Native GGUF `block_q6_K` = 210 bytes / 256 weights:
//   offset   0..127: uint8_t ql[128]    (lower 4 bits)
//   offset 128..191: uint8_t qh[64]     (upper 2 bits)
//   offset 192..207: int8_t  scales[16] (signed 8-bit scale per 16 elements)
//   offset 208..209: fp16    d          (super-block scale)
//
// llama.cpp `dequantize_row_q6_K` 4-quadrant layout, per 128-weight half `h`
// (`ql += 64*h, qh += 32*h, sc += 8*h`), `l` in 0..31, `is = l/16`:
//   w[128h +  0 + l] = d * sc[is+0] * (((ql[l   ] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32)
//   w[128h + 32 + l] = d * sc[is+2] * (((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
//   w[128h + 64 + l] = d * sc[is+4] * (((ql[l   ] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32)
//   w[128h + 96 + l] = d * sc[is+6] * (((ql[l+32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32)
// k_sub (0..3) selects the 64-weight quarter: half = k_sub >> 1, part = k_sub & 1.
//
// ---------------------------------------------------------------------------
// DMA layout: 4-byte aligned windows, even/odd row halves (review 2.3 #1)
// ---------------------------------------------------------------------------
// 210 B is not a multiple of 4, but ShimDMA / MemTile DMA move 32-bit words.
// The block of (row n, superblock kb) starts at byte s = 210 * (n*nb + kb), so
// s % 4 is 0 or 2 (never 1/3). The Shim therefore delivers a 53-word (212 B)
// window starting at word floor(s/4) per (row, kb); the block begins at byte
// offset `off` in {0, 2} inside the window. One L1 object = one superblock index
// for 2*NH rows: windows [0, NH) are the EVEN rows (n0 + 2j), windows [NH, 2*NH)
// the ODD rows (n0 + 2j + 1); each half has a constant `off` (off_e, off_o).
//   NH = 16  ->  n_core = 32 (N_macro = 256), object = 32 * 212 B = 6784 B
//   NH =  8  ->  n_core = 16 (N_macro = 128), object = 16 * 212 B = 3392 B (~3360 B)
// Output columns are interleaved: C[m, 2*j + 0] = even[j], C[m, 2*j + 1] = odd[j].
// The odd-K problem (K/256 odd, e.g. K = 768, 3840) needs no special case: the
// 2-row structure makes every (even-row, odd-row) pair start 4-byte aligned.
// ============================================================================

#include "aie2p_common.h"

constexpr int XDNA_Q6K_WIN_BYTES = 212; // 53 words

// Static accumulators (L1 .bss): [0] = even rows, [1] = odd rows, each [M_CORE, NH] fp32.
alignas(64) static float g_q6k_acc[2][XDNA_AIE_M_CORE * 16];

// Realigned copy of the current object's blocks: row stride 224 B (16-byte multiple) so all vector
// loads below are 16B-aligned. aie_api load_unaligned_v returns truncated-address data on real
// AIE2P silicon (mlir-aie 1.4.5 / llvm-aie 22, measured), so we never issue unaligned vector loads.
constexpr int XDNA_Q6K_ROW_STRIDE = 224;
alignas(64) static uint8_t g_q6k_blk[32 * XDNA_Q6K_ROW_STRIDE];

// Copy `n_rows` 53-word windows into g_q6k_blk, dropping the 0/2-byte lead-in (`off`).
static inline void q6k_realign(const uint8_t * XDNA_RESTRICT win, int n_rows, int off, uint8_t * XDNA_RESTRICT dst0) noexcept {
    for (int w = 0; w < n_rows; ++w) {
        const uint32_t * s = reinterpret_cast<const uint32_t *>(win + w * XDNA_Q6K_WIN_BYTES);
        uint32_t * d = reinterpret_cast<uint32_t *>(dst0 + w * XDNA_Q6K_ROW_STRIDE);
        if (off == 0) {
            for (int i = 0; i < 53; ++i) d[i] = s[i];
        } else {
            for (int i = 0; i < 52; ++i) d[i] = (s[i] >> 16) | (s[i + 1] << 16);
            d[52] = s[52] >> 16;
        }
    }
}

// Dequantize one 64-weight quarter (`k_sub`) of NH rows -> transposed BF16 B_out[64, NH].
// `rows` points at the first realigned row (stride 224 B) of this half.
template <int NH>
static inline void deq_q6k_half(
    const uint8_t * XDNA_RESTRICT rows, int k_sub, bfloat16 * XDNA_RESTRICT B_out) noexcept {
    static_assert(NH == 8 || NH == 16, "NH must be 8 or 16");
    const int half = (k_sub >> 1) & 1;
    const int part = k_sub & 1;
    const int ql_off = 0 + half * 64;
    const int qh_off = 128 + half * 32;
    const int sc_off = 192 + half * 8;
    const aie::vector<float, 16> bias32 = aie::broadcast<float, 16>(32.0f);
    alignas(32) bfloat16 rows_bf16[8][64];

    for (int n_blk = 0; n_blk < NH / 8; ++n_blk) {
        for (int j = 0; j < 8; ++j)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const uint8_t * blk = rows + (n_blk * 8 + j) * XDNA_Q6K_ROW_STRIDE;
            const float d = xdna_fp16_to_fp32(xdna_load_u16_unaligned(blk + 208));
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + sc_off);

            const aie::vector<uint8_t, 32> ql_a = xdna_load_u8x32_a16(blk + ql_off);
            const aie::vector<uint8_t, 32> ql_b = xdna_load_u8x32_a16(blk + ql_off + 32);
            const aie::vector<uint8_t, 32> qh_v = xdna_load_u8x32_a16(blk + qh_off);

            // (low-nibble | high-nibble) selectors; all AND ops run on 32-lane (256-bit) vectors
            // because 128-bit u8 G_AND is not legalized by Peano aie2p.
            aie::vector<uint8_t, 32> m_a, m_b, h_a, h_b;
            if (part == 0) {
                m_a = xdna_and_u8(ql_a, 0x0F);
                m_b = xdna_and_u8(ql_b, 0x0F);
                h_a = xdna_and_u8(qh_v, 0x03);
                h_b = xdna_and_u8(qh_v, 0x0C);
            } else {
                m_a = xdna_and_u8(ql_a, 0xF0);
                m_b = xdna_and_u8(ql_b, 0xF0);
                h_a = xdna_and_u8(qh_v, 0x30);
                h_b = xdna_and_u8(qh_v, 0xC0);
            }
            // part 0: q1 = m_a + 16*h_a - 32 ; q2 = m_b + 4*h_b - 32
            // part 1: q3 = m_a/16 + h_a - 32 ; q4 = m_b/16 + h_b/4 - 32
            const float k_m = (part == 0) ? 1.0f : 0.0625f;
            const float k_ha = (part == 0) ? 16.0f : 1.0f;
            const float k_hb = (part == 0) ? 4.0f : 0.25f;

            for (int is = 0; is < 2; ++is) {
                const aie::vector<float, 16> ma_f = xdna_u8_vec_to_f32<16>(m_a.template extract<16>(is));
                const aie::vector<float, 16> mb_f = xdna_u8_vec_to_f32<16>(m_b.template extract<16>(is));
                const aie::vector<float, 16> ha_f = xdna_u8_vec_to_f32<16>(h_a.template extract<16>(is));
                const aie::vector<float, 16> hb_f = xdna_u8_vec_to_f32<16>(h_b.template extract<16>(is));

                const aie::vector<float, 16> t_a = xdna_vec_fma_f32<16>(ha_f, k_ha, xdna_vec_mul_f32<16>(ma_f, k_m));
                const aie::vector<float, 16> t_b = xdna_vec_fma_f32<16>(hb_f, k_hb, xdna_vec_mul_f32<16>(mb_f, k_m));
                const aie::vector<float, 16> q_a = aie::sub(t_a, bias32);
                const aie::vector<float, 16> q_b = aie::sub(t_b, bias32);

                const float ds_a = d * static_cast<float>(sc[is + 0 + 4 * part]);
                const float ds_b = d * static_cast<float>(sc[is + 2 + 4 * part]);
                aie::store_v(&rows_bf16[j][ 0 + is * 16], xdna_vec_mul_bf16<16>(q_a, ds_a));
                aie::store_v(&rows_bf16[j][32 + is * 16], xdna_vec_mul_bf16<16>(q_b, ds_b));
            }
        }
        xdna_transpose_store_8x64<NH>(rows_bf16, B_out, n_blk);
    }
}

template <int M_CORE, int NH>
static inline void q6k_zero_acc() noexcept {
    const aie::vector<float, 16> z = aie::zeros<float, 16>();
    for (int h = 0; h < 2; ++h)
        for (int i = 0; i < (M_CORE * NH) / 16; ++i)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 64)
        {
            aie::store_v(&g_q6k_acc[h][i * 16], z);
        }
}

template <int M_CORE, int NH>
static inline void q6k_gemm_quarter(
    const bfloat16 * XDNA_RESTRICT A, const uint8_t * XDNA_RESTRICT Bobj,
    int32_t k_sub, int32_t off_e, int32_t off_o) noexcept {
    xdna_set_rne();
    alignas(32) bfloat16 B_tile[XDNA_AIE_K_CORE * NH];
    if (k_sub == 0) {   // new object: realign once, reuse for k_sub 1..3
        q6k_realign(Bobj, NH, off_e, g_q6k_blk);
        q6k_realign(Bobj + NH * XDNA_Q6K_WIN_BYTES, NH, off_o, g_q6k_blk + NH * XDNA_Q6K_ROW_STRIDE);
    }
    deq_q6k_half<NH>(g_q6k_blk, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<M_CORE, NH>(A, B_tile, g_q6k_acc[0]);
    deq_q6k_half<NH>(g_q6k_blk + NH * XDNA_Q6K_ROW_STRIDE, k_sub, B_tile);
    xdna_xgemm_bf16_nn_core<M_CORE, NH>(A, B_tile, g_q6k_acc[1]);
}

// Interleave even/odd accumulators into the dense C tile [M_CORE, 2*NH]
template <int M_CORE, int NH>
static inline void q6k_store_c(float * XDNA_RESTRICT C) noexcept {
    for (int r = 0; r < M_CORE; ++r) {
        const float * pe = &g_q6k_acc[0][r * NH];
        const float * po = &g_q6k_acc[1][r * NH];
        float * pc = C + r * (2 * NH);
        for (int j = 0; j < NH; ++j) {
            pc[2 * j + 0] = pe[j];
            pc[2 * j + 1] = po[j];
        }
    }
}

extern "C" {

// ---- n_core = 32 (NH = 16, N_macro = 256) ----------------------------------
void q6k_zero_acc_64x16() { q6k_zero_acc<64, 16>(); }
void q6k_zero_acc_32x16() { q6k_zero_acc<32, 16>(); }
void xgemm_q6k_core_64x64x32(const bfloat16 * A, const uint8_t * B, int32_t k_sub, int32_t off_e, int32_t off_o) {
    q6k_gemm_quarter<64, 16>(A, B, k_sub, off_e, off_o);
}
void xgemm_q6k_core_32x64x32(const bfloat16 * A, const uint8_t * B, int32_t k_sub, int32_t off_e, int32_t off_o) {
    q6k_gemm_quarter<32, 16>(A, B, k_sub, off_e, off_o);
}
void q6k_store_c_64x32(float * C) { q6k_store_c<64, 16>(C); }
void q6k_store_c_32x32(float * C) { q6k_store_c<32, 16>(C); }

// ---- n_core = 16 (NH = 8, N_macro = 128): 3392 B / superblock-row-group ----
void q6k_zero_acc_64x8() { q6k_zero_acc<64, 8>(); }
void q6k_zero_acc_32x8() { q6k_zero_acc<32, 8>(); }
void xgemm_q6k_core_64x64x16(const bfloat16 * A, const uint8_t * B, int32_t k_sub, int32_t off_e, int32_t off_o) {
    q6k_gemm_quarter<64, 8>(A, B, k_sub, off_e, off_o);
}
void xgemm_q6k_core_32x64x16(const bfloat16 * A, const uint8_t * B, int32_t k_sub, int32_t off_e, int32_t off_o) {
    q6k_gemm_quarter<32, 8>(A, B, k_sub, off_e, off_o);
}
void q6k_store_c_64x16(float * C) { q6k_store_c<64, 8>(C); }
void q6k_store_c_32x16(float * C) { q6k_store_c<32, 8>(C); }

} // extern "C"
