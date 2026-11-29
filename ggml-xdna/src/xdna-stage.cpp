// ggml-xdna — Module 2: Activation Staging & MoE Gather/Scatter
//
// Implements the activation staging contract declared in src/xdna_common.hpp:
//   * M/N tile padding helpers (R-5 kernel ladder geometry)
//   * FP32 / F16 -> BF16 row conversion (AVX-512 BF16 fast path + IEEE-754 RNE scalar path)
//   * row-major [M_padded, K] activation staging honouring arbitrary src1 strides
//   * [M_real, N_real] FP32 unstaging back into a possibly strided dst tensor
//   * GGML_OP_MUL_MAT_ID expert grouping + gather/scatter helpers
//
// All routines are host-side and must never throw: they run inside the graph
// compute path, where an exception escaping a C ABI boundary would abort
// llama-server (R-9 / R-3).

#include "xdna_common.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__) || (defined(__AVX512BF16__) && defined(__AVX512VL__))
#    include <immintrin.h>
#endif

#if defined(__AVX512BF16__) && defined(__AVX512VL__)
#    define XDNA_STAGE_HAS_AVX512BF16 1
#else
#    define XDNA_STAGE_HAS_AVX512BF16 0
#endif

namespace xdna {
namespace {

// Scratch depth used by the strided gather / f16 conversion helpers. Keeps the
// staging path allocation-free (1 KiB of stack per helper invocation).
constexpr size_t XDNA_STAGE_SCRATCH = 256;

// True IEEE-754 round-to-nearest-even float32 -> bfloat16 (bit truncated).
// Canonicalises every NaN to the positive quiet NaN 0x7fc0 so that padded or
// defective activations cannot poison accumulator tiles with signalling NaNs.
inline uint16_t f32_to_bf16_bits(float f) noexcept {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return 0x7fc0U;
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<uint16_t>(u >> 16);
}

inline size_t type_elem_size(ggml_type type) noexcept {
    switch (type) {
        case GGML_TYPE_F32:  return sizeof(float);
        case GGML_TYPE_BF16: return sizeof(uint16_t);
        case GGML_TYPE_F16:  return sizeof(ggml_fp16_t);
        default:             return 0;
    }
}

#if XDNA_STAGE_HAS_AVX512BF16
// Flags 16 lanes that the AVX-512 BF16 conversion instructions cannot handle
// bit-exactly on this silicon:
//   * subnormals - AMD Zen 3+/Zen 4+/Zen 5 VCVTNEPS2BF16 flushes them to zero,
//                  while the contract requires true IEEE-754 RNE;
//   * NaNs       - hardware preserves payloads, the contract requires 0x7fc0.
inline __mmask16 bf16_needs_scalar(__m512 v) noexcept {
    const __m512i u  = _mm512_castps_si512(v);
    const __m512i a  = _mm512_and_si512(u, _mm512_set1_epi32(0x7fffffff));
    const __m512i z  = _mm512_setzero_si512();
    const __mmask16 zero = _mm512_cmpeq_epi32_mask(a, z);
    const __mmask16 sub  = _mm512_cmplt_epu32_mask(a, _mm512_set1_epi32(0x00800000));
    const __mmask16 nan  = _mm512_cmpgt_epu32_mask(a, _mm512_set1_epi32(0x7f800000));
    return static_cast<__mmask16>((sub & static_cast<__mmask16>(~zero)) | nan);
}
#endif

// Gathers `n` elements of `type` at `src` (element stride `elem_stride` bytes)
// and writes them as BF16 into `dst`. Zero-fills `dst` when the type is not a
// staging-supported float flavour so padding never leaks uninitialised bytes.
void convert_strided_to_bf16(
        const char * src,
        size_t       elem_stride,
        ggml_type    type,
        uint16_t *   dst,
        int64_t      n) noexcept {
    if (n <= 0) {
        return;
    }
    const size_t esize = type_elem_size(type);
    if (esize == 0) {
        std::memset(dst, 0, static_cast<size_t>(n) * sizeof(uint16_t));
        return;
    }

    if (elem_stride == esize) {
        switch (type) {
            case GGML_TYPE_F32:
                xdna_f32_to_bf16_row(reinterpret_cast<const float *>(src), dst, static_cast<size_t>(n));
                return;
            case GGML_TYPE_BF16:
                std::memcpy(dst, src, static_cast<size_t>(n) * sizeof(uint16_t));
                return;
            case GGML_TYPE_F16:
                xdna_f16_to_bf16_row(reinterpret_cast<const ggml_fp16_t *>(src), dst, static_cast<size_t>(n));
                return;
            default:
                break;
        }
    }

    float scratch[XDNA_STAGE_SCRATCH];
    int64_t done = 0;
    while (done < n) {
        const int64_t chunk = std::min<int64_t>(static_cast<int64_t>(XDNA_STAGE_SCRATCH), n - done);
        for (int64_t j = 0; j < chunk; ++j) {
            const char * p = src + static_cast<size_t>(done + j) * elem_stride;
            switch (type) {
                case GGML_TYPE_F32: {
                    float v;
                    std::memcpy(&v, p, sizeof(v));
                    scratch[j] = v;
                    break;
                }
                case GGML_TYPE_BF16: {
                    uint16_t b;
                    std::memcpy(&b, p, sizeof(b));
                    scratch[j] = xdna_bf16_to_f32_scalar(b);
                    break;
                }
                case GGML_TYPE_F16: {
                    ggml_fp16_t h;
                    std::memcpy(&h, p, sizeof(h));
                    scratch[j] = ggml_fp16_to_fp32(h);
                    break;
                }
                default:
                    scratch[j] = 0.0f;
                    break;
            }
        }
        xdna_f32_to_bf16_row(scratch, dst + done, static_cast<size_t>(chunk));
        done += chunk;
    }
}

// Writes `n` contiguous FP32 values from `src` into `dst_row`, honouring the
// destination tensor's element type and element stride (nb[0]).
void write_row_from_f32(
        const float *        src,
        struct ggml_tensor * dst,
        char *               dst_row,
        int64_t              n) noexcept {
    if (n <= 0) {
        return;
    }
    const size_t nb0 = dst->nb[0];
    switch (dst->type) {
        case GGML_TYPE_F32:
            if (nb0 == sizeof(float)) {
                std::memcpy(dst_row, src, static_cast<size_t>(n) * sizeof(float));
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    std::memcpy(dst_row + static_cast<size_t>(j) * nb0, src + j, sizeof(float));
                }
            }
            return;
        case GGML_TYPE_BF16:
            if (nb0 == sizeof(uint16_t)) {
                xdna_f32_to_bf16_row(src, reinterpret_cast<uint16_t *>(dst_row), static_cast<size_t>(n));
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    const uint16_t b = f32_to_bf16_bits(src[j]);
                    std::memcpy(dst_row + static_cast<size_t>(j) * nb0, &b, sizeof(b));
                }
            }
            return;
        case GGML_TYPE_F16:
            if (nb0 == sizeof(ggml_fp16_t)) {
                ggml_fp32_to_fp16_row(src, reinterpret_cast<ggml_fp16_t *>(dst_row), n);
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    const ggml_fp16_t h = ggml_fp32_to_fp16(src[j]);
                    std::memcpy(dst_row + static_cast<size_t>(j) * nb0, &h, sizeof(h));
                }
            }
            return;
        default:
            // Defensive: unknown dtype is treated as raw FP32 bytes.
            if (nb0 == sizeof(float)) {
                std::memcpy(dst_row, src, static_cast<size_t>(n) * sizeof(float));
            } else {
                for (int64_t j = 0; j < n; ++j) {
                    std::memcpy(dst_row + static_cast<size_t>(j) * nb0, src + j, sizeof(float));
                }
            }
            return;
    }
}

} // namespace

// ============================================================================
// Tile geometry padding (R-5)
// ============================================================================

size_t xdna_pad_m(size_t m_real) noexcept {
    if (m_real <= 32) {
        // XGEMM-S small-M tile; also the answer for the degenerate M == 0 case.
        return 32;
    }
    return ((m_real + XDNA_M_STEP - 1) / XDNA_M_STEP) * XDNA_M_STEP;
}

size_t xdna_pad_n(size_t n_real) noexcept {
    if (n_real == 0) {
        return XDNA_N_STEP;
    }
    return ((n_real - 1) / XDNA_N_STEP + 1) * XDNA_N_STEP;
}

size_t xdna_pad_n_for_dtype(size_t n_real, ggml_type wtype) noexcept {
    const size_t step = (wtype == GGML_TYPE_Q6_K) ? XDNA_N_STEP_Q6K : XDNA_N_STEP;
    if (n_real == 0) {
        return step;
    }
    return ((n_real - 1) / step + 1) * step;
}

// ============================================================================
// FP32 / F16 -> BF16 conversion (strict IEEE-754 RNE) & FP32 accumulation
// ============================================================================

void xdna_f32_to_bf16_row(const float * src, uint16_t * dst_bf16, size_t n) noexcept {
    if (src == nullptr || dst_bf16 == nullptr || n == 0) {
        return;
    }

    size_t i = 0;

#if XDNA_STAGE_HAS_AVX512BF16
    // 32 floats -> 32 BF16 per iteration (two VCVTNEPS2BF16 halves fused by VCVTNE2PS2BF16).
    for (; i + 32 <= n; i += 32) {
        const __m512 v_lo = _mm512_loadu_ps(src + i);
        const __m512 v_hi = _mm512_loadu_ps(src + i + 16);
        if (bf16_needs_scalar(v_lo) | bf16_needs_scalar(v_hi)) {
            for (size_t j = i; j < i + 32; ++j) {
                dst_bf16[j] = f32_to_bf16_bits(src[j]);
            }
            continue;
        }
        const __m512bh packed = _mm512_cvtne2ps_pbh(v_hi, v_lo);
        _mm512_storeu_si512(reinterpret_cast<void *>(dst_bf16 + i), reinterpret_cast<__m512i>(packed));
    }

    // 16 floats -> 16 BF16 per iteration.
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        if (bf16_needs_scalar(v)) {
            for (size_t j = i; j < i + 16; ++j) {
                dst_bf16[j] = f32_to_bf16_bits(src[j]);
            }
            continue;
        }
        const __m256bh packed = _mm512_cvtneps_pbh(v);
        _mm256_storeu_si256(reinterpret_cast<__m256i *>(dst_bf16 + i), reinterpret_cast<__m256i>(packed));
    }
#endif

    // Scalar tail + portable fallback (true IEEE-754 round-to-nearest-even).
    for (; i < n; ++i) {
        dst_bf16[i] = f32_to_bf16_bits(src[i]);
    }
}

void xdna_f16_to_bf16_row(const ggml_fp16_t * src, uint16_t * dst_bf16, size_t n) noexcept {
    if (src == nullptr || dst_bf16 == nullptr || n == 0) {
        return;
    }
    float scratch[XDNA_STAGE_SCRATCH];
    size_t done = 0;
    while (done < n) {
        const size_t chunk = std::min(XDNA_STAGE_SCRATCH, n - done);
        ggml_fp16_to_fp32_row(src + done, scratch, static_cast<int64_t>(chunk));
        xdna_f32_to_bf16_row(scratch, dst_bf16 + done, chunk);
        done += chunk;
    }
}

float xdna_bf16_to_f32_scalar(uint16_t bits) noexcept {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void xdna_accumulate_f32_row(float * dst, const float * partial, size_t n) noexcept {
    if (dst == nullptr || partial == nullptr || n == 0) {
        return;
    }
    size_t i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= n; i += 16) {
        const __m512 d = _mm512_loadu_ps(dst + i);
        const __m512 p = _mm512_loadu_ps(partial + i);
        _mm512_storeu_ps(dst + i, _mm512_add_ps(d, p));
    }
#endif
#if defined(__AVX2__)
    for (; i + 8 <= n; i += 8) {
        const __m256 d = _mm256_loadu_ps(dst + i);
        const __m256 p = _mm256_loadu_ps(partial + i);
        _mm256_storeu_ps(dst + i, _mm256_add_ps(d, p));
    }
#endif
    for (; i < n; ++i) {
        dst[i] += partial[i];
    }
}

// ============================================================================
// Activation staging / unstaging
// ============================================================================

void xdna_stage_activations_bf16_subrange(
        const struct ggml_tensor * src1,
        uint16_t *                 dst_bf16,
        int64_t                    k_offset,
        int64_t                    k_len,
        int64_t                    m_offset,
        int64_t                    m_real,
        int64_t                    m_padded,
        int64_t                    batch_idx0,
        int64_t                    batch_idx1) noexcept {
    if (src1 == nullptr || dst_bf16 == nullptr || src1->data == nullptr) {
        return;
    }
    if (k_len <= 0 || m_padded <= 0 || k_offset < 0 || m_offset < 0) {
        return;
    }
    if (m_padded < m_real) {
        m_real = m_padded;
    }
    if (m_real < 0) {
        m_real = 0;
    }

    const size_t esize = type_elem_size(src1->type);
    const char * base  = static_cast<const char *>(src1->data)
                       + batch_idx0 * static_cast<int64_t>(src1->nb[2])
                       + batch_idx1 * static_cast<int64_t>(src1->nb[3]);

    for (int64_t m = 0; m < m_real; ++m) {
        const char * row = base
                         + (m_offset + m) * static_cast<int64_t>(src1->nb[1])
                         + k_offset * static_cast<int64_t>(src1->nb[0]);
        uint16_t * drow = dst_bf16 + static_cast<size_t>(m) * static_cast<size_t>(k_len);
        if (esize == 0) {
            std::memset(drow, 0, static_cast<size_t>(k_len) * sizeof(uint16_t));
            continue;
        }
        convert_strided_to_bf16(row, src1->nb[0], src1->type, drow, k_len);
    }

    // CRITICAL: zero-fill the padded tail so no NaN/garbage accumulator tile is ever fed.
    if (m_padded > m_real) {
        std::memset(dst_bf16 + static_cast<size_t>(m_real) * static_cast<size_t>(k_len), 0,
                    static_cast<size_t>(m_padded - m_real) * static_cast<size_t>(k_len) * sizeof(uint16_t));
    }
}

void xdna_stage_activations_bf16(
        const struct ggml_tensor * src1,
        uint16_t *                 dst_bf16,
        int64_t                    K,
        int64_t                    M_real,
        int64_t                    M_padded,
        int64_t                    batch_idx0,
        int64_t                    batch_idx1) noexcept {
    xdna_stage_activations_bf16_subrange(
        src1, dst_bf16, /*k_offset=*/0, K, /*m_offset=*/0, M_real, M_padded, batch_idx0, batch_idx1);
}

void xdna_unstage_output_f32_subrange(
        const float *        src_c_padded,
        struct ggml_tensor * dst,
        int64_t              N_real,
        int64_t              N_padded,
        int64_t              m_offset,
        int64_t              m_real,
        int64_t              batch_idx0,
        int64_t              batch_idx1,
        bool                 accumulate) noexcept {
    if (src_c_padded == nullptr || dst == nullptr || dst->data == nullptr) {
        return;
    }
    if (N_real <= 0 || m_real <= 0 || m_offset < 0) {
        return;
    }
    if (N_padded < N_real) {
        N_padded = N_real;
    }

    char * base = static_cast<char *>(dst->data)
                + batch_idx0 * static_cast<int64_t>(dst->nb[2])
                + batch_idx1 * static_cast<int64_t>(dst->nb[3]);

    const size_t nb0 = dst->nb[0];
    for (int64_t m = 0; m < m_real; ++m) {
        const float * srow = src_c_padded + static_cast<size_t>(m) * static_cast<size_t>(N_padded);
        char *        drow = base + (m_offset + m) * static_cast<int64_t>(dst->nb[1]);
        if (!accumulate) {
            write_row_from_f32(srow, dst, drow, N_real);
            continue;
        }

        if (dst->type == GGML_TYPE_F32 && nb0 == sizeof(float)) {
            xdna_accumulate_f32_row(reinterpret_cast<float *>(drow), srow, static_cast<size_t>(N_real));
            continue;
        }

        // Strided F32 or non-F32 destination: accumulate through stack scratch without heap alloc.
        float scratch[XDNA_STAGE_SCRATCH];
        int64_t done = 0;
        while (done < N_real) {
            const int64_t chunk = std::min<int64_t>(static_cast<int64_t>(XDNA_STAGE_SCRATCH), N_real - done);
            for (int64_t j = 0; j < chunk; ++j) {
                const char * p = drow + static_cast<size_t>(done + j) * nb0;
                switch (dst->type) {
                    case GGML_TYPE_BF16: {
                        uint16_t b;
                        std::memcpy(&b, p, sizeof(b));
                        scratch[j] = xdna_bf16_to_f32_scalar(b);
                        break;
                    }
                    case GGML_TYPE_F16: {
                        ggml_fp16_t h;
                        std::memcpy(&h, p, sizeof(h));
                        scratch[j] = ggml_fp16_to_fp32(h);
                        break;
                    }
                    case GGML_TYPE_F32:
                    default: {
                        float v;
                        std::memcpy(&v, p, sizeof(v));
                        scratch[j] = v;
                        break;
                    }
                }
            }
            xdna_accumulate_f32_row(scratch, srow + done, static_cast<size_t>(chunk));
            write_row_from_f32(scratch, dst, drow + static_cast<size_t>(done) * nb0, chunk);
            done += chunk;
        }
    }
}

void xdna_unstage_output_f32(
        const float *        src_c_padded,
        struct ggml_tensor * dst,
        int64_t              N_real,
        int64_t              N_padded,
        int64_t              M_real,
        int64_t              batch_idx0,
        int64_t              batch_idx1) noexcept {
    xdna_unstage_output_f32_subrange(
        src_c_padded, dst, N_real, N_padded, /*m_offset=*/0, M_real, batch_idx0, batch_idx1, /*accumulate=*/false);
}

// ============================================================================
// GGML_OP_MUL_MAT_ID grouping / gather / scatter
// ============================================================================
//
// ggml shapes (see ggml_mul_mat_id() in ggml.c):
//   src0 : [K, N, n_expert]              row-major weights, one matrix per expert
//   src1 : [K, n_expert_used, n_tokens]  activations (ne[1] may be broadcast)
//   ids  : [n_expert_used, n_tokens]     GGML_TYPE_I32, may be strided (nb[0], nb[1])
//   dst  : [N, n_expert_used, n_tokens]  FP32
//
// ggml-cpu assigns ids[t][e] to expert histogram bucket `ids[t][e]` and stores
// the (expert_slot = e, token = t) pair, executed in (token-major, slot-minor)
// order; we reproduce that ordering exactly so gathered rows line up with the
// reference scatter targets.

std::vector<XdnaExpertGroup> xdna_group_mul_mat_id(
        const struct ggml_tensor * ids,
        int32_t                    n_expert) {
    std::vector<XdnaExpertGroup> groups;
    if (ids == nullptr || ids->data == nullptr || n_expert <= 0) {
        return groups;
    }
    if (ids->type != GGML_TYPE_I32) {
        return groups;
    }
    const int64_t n_slots  = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (n_slots <= 0 || n_tokens <= 0) {
        return groups;
    }

    std::vector<std::vector<XdnaExpertAssignment>> buckets(static_cast<size_t>(n_expert));
    for (int64_t token_col = 0; token_col < n_tokens; ++token_col) {
        for (int64_t slot = 0; slot < n_slots; ++slot) {
            const char * p = static_cast<const char *>(ids->data)
                           + slot * static_cast<int64_t>(ids->nb[0])
                           + token_col * static_cast<int64_t>(ids->nb[1]);
            int32_t expert_id = 0;
            std::memcpy(&expert_id, p, sizeof(expert_id));
            if (expert_id < 0 || expert_id >= n_expert) {
                continue; // Defensive: ggml asserts ids are in range.
            }
            buckets[static_cast<size_t>(expert_id)].push_back(
                XdnaExpertAssignment{ static_cast<int32_t>(token_col), static_cast<int32_t>(slot) });
        }
    }

    groups.reserve(static_cast<size_t>(n_expert));
    for (int32_t e = 0; e < n_expert; ++e) {
        std::vector<XdnaExpertAssignment> & bucket = buckets[static_cast<size_t>(e)];
        if (bucket.empty()) {
            continue; // Only experts with >= 1 assigned token are dispatched.
        }
        XdnaExpertGroup group;
        group.expert_id   = e;
        group.assignments = std::move(bucket);
        groups.push_back(std::move(group));
    }
    return groups;
}

void xdna_gather_expert_activations_bf16(
        const struct ggml_tensor * src1,
        const XdnaExpertGroup &    group,
        uint16_t *                 dst_bf16,
        int64_t                    K,
        int64_t                    M_padded) noexcept {
    if (src1 == nullptr || dst_bf16 == nullptr || src1->data == nullptr) {
        return;
    }
    if (K <= 0 || M_padded <= 0 || src1->ne[1] <= 0) {
        return;
    }

    const int64_t n_rows = std::min<int64_t>(static_cast<int64_t>(group.assignments.size()), M_padded);
    const size_t  esize  = type_elem_size(src1->type);

    for (int64_t i = 0; i < n_rows; ++i) {
        const XdnaExpertAssignment & a = group.assignments[static_cast<size_t>(i)];
        // ggml broadcasts src1 across expert slots when src1->ne[1] == 1.
        const int64_t slot_col = static_cast<int64_t>(a.slot_idx) % src1->ne[1];
        const char * col = static_cast<const char *>(src1->data)
                         + slot_col * static_cast<int64_t>(src1->nb[1])
                         + a.token_col * static_cast<int64_t>(src1->nb[2]);
        uint16_t * drow = dst_bf16 + static_cast<size_t>(i) * static_cast<size_t>(K);
        if (esize == 0) {
            std::memset(drow, 0, static_cast<size_t>(K) * sizeof(uint16_t));
            continue;
        }
        convert_strided_to_bf16(col, src1->nb[0], src1->type, drow, K);
    }

    if (M_padded > n_rows) {
        std::memset(dst_bf16 + static_cast<size_t>(n_rows) * static_cast<size_t>(K), 0,
                    static_cast<size_t>(M_padded - n_rows) * static_cast<size_t>(K) * sizeof(uint16_t));
    }
}

void xdna_scatter_expert_output_f32(
        const float *              src_c_padded,
        struct ggml_tensor *       dst,
        const XdnaExpertGroup &    group,
        int64_t                    N_real,
        int64_t                    N_padded) noexcept {
    if (src_c_padded == nullptr || dst == nullptr || dst->data == nullptr) {
        return;
    }
    if (N_real <= 0) {
        return;
    }
    if (N_padded < N_real) {
        N_padded = N_real;
    }

    const size_t n_rows = group.assignments.size();
    for (size_t i = 0; i < n_rows; ++i) {
        const XdnaExpertAssignment & a = group.assignments[i];
        const float * srow = src_c_padded + i * static_cast<size_t>(N_padded);
        char * dcol = static_cast<char *>(dst->data)
                    + a.slot_idx * static_cast<int64_t>(dst->nb[1])
                    + a.token_col * static_cast<int64_t>(dst->nb[2]);
        write_row_from_f32(srow, dst, dcol, N_real);
    }
}

// ============================================================================
// Out-of-range (unused-slot) MUL_MAT_ID / ADD_ID ids
// ============================================================================
namespace {

inline int32_t read_id_at(const struct ggml_tensor * ids, int64_t slot, int64_t token) noexcept {
    const char * p = static_cast<const char *>(ids->data)
                   + slot  * static_cast<int64_t>(ids->nb[0])
                   + token * static_cast<int64_t>(ids->nb[1]);
    int32_t id = 0;
    std::memcpy(&id, p, sizeof(id));
    return id;
}

// Zeroes the dst row that ids[slot, token] selects. Every skip case describes a
// row the reference CPU either memsets or never writes, so the only safe content
// is zero.
void zero_row_of(struct ggml_tensor * dst, int64_t n_out, int64_t slot, int64_t token) noexcept {
    char * row = static_cast<char *>(dst->data)
               + slot  * static_cast<int64_t>(dst->nb[1])
               + token * static_cast<int64_t>(dst->nb[2]);
    if (dst->nb[0] == sizeof(float)) {
        std::memset(row, 0, static_cast<size_t>(n_out) * sizeof(float));
    } else {
        for (int64_t j = 0; j < n_out; ++j) {
            std::memset(row + static_cast<size_t>(j) * dst->nb[0], 0, sizeof(float));
        }
    }
}

// Zeroes every MUL_MAT_ID destination row whose id is skipped: negative (the
// reference CPU's unused slot) and/or >= n_expert (dropped by the NPU grouping,
// out of bounds for a CPU). Rows selected by an in-range id are left untouched.
void zero_skipped_mul_mat_id_rows(struct ggml_tensor * dst, bool negative, bool above) noexcept {
    if (dst == nullptr || dst->data == nullptr || dst->type != GGML_TYPE_F32) {
        return;
    }
    const struct ggml_tensor * ids  = dst->src[2];
    const struct ggml_tensor * src0 = dst->src[0];
    if (ids == nullptr || ids->data == nullptr || ids->type != GGML_TYPE_I32 ||
        src0 == nullptr || src0->ne[2] <= 0) {
        return;
    }
    const int64_t n_expert = src0->ne[2];
    // dst is [N, n_expert_used, n_tokens]; slot/token map 1:1 onto ids' axes.
    const int64_t n_slots  = std::min(ids->ne[0], dst->ne[1]);
    const int64_t n_tokens = std::min(ids->ne[1], dst->ne[2]);
    const int64_t n_out    = dst->ne[0];
    if (n_slots <= 0 || n_tokens <= 0 || n_out <= 0) {
        return;
    }
    for (int64_t token = 0; token < n_tokens; ++token) {
        for (int64_t slot = 0; slot < n_slots; ++slot) {
            const int32_t id = read_id_at(ids, slot, token);
            const bool skip = (negative && id < 0) ||
                              (above && static_cast<int64_t>(id) >= n_expert);
            if (skip) {
                zero_row_of(dst, n_out, slot, token);
            }
        }
    }
}

} // namespace

void xdna_zero_negative_id_rows(struct ggml_tensor * dst) noexcept {
    zero_skipped_mul_mat_id_rows(dst, true, false);
}

void xdna_zero_out_of_range_id_rows(struct ggml_tensor * dst) noexcept {
    zero_skipped_mul_mat_id_rows(dst, false, true);
}

#if !defined(GGML_XDNA_CPU_ACCEPTS_NEG_IDS)
namespace {

// An id a CPU can use selects a real row: a MUL_MAT_ID expert or an ADD_ID bias
// row. ggml_mul_mat_id passes -1 for an unused slot; anything else outside the
// row count is a corrupt id that a CPU indexes out of bounds.
inline bool id_in_range(int32_t id, int64_t n_rows) noexcept {
    return id >= 0 && static_cast<int64_t>(id) < n_rows;
}

// True when an ids tensor can be scanned and bounded: present, I32, and with a
// non-empty (slot, token) extent. Those are the only axes either CPU id op reads
// (src2->nb[0]/nb[1] indexed by src0's i1/i2).
inline bool ids_valid(const struct ggml_tensor * ids) noexcept {
    return ids != nullptr && ids->data != nullptr && ids->type == GGML_TYPE_I32 &&
           ids->ne[0] > 0 && ids->ne[1] > 0;
}

// Calls fn(id, flat_index) for every element of an ids tensor, in the order a
// contiguous rewrite stores them. Ids may be strided, a view, or declare more
// than two planes; the CPU only reads [ne0, ne1] but the rewrite must cover the
// whole tensor so the shadow is always representable.
template <typename Fn>
inline void for_each_id(const struct ggml_tensor * ids, Fn && fn) noexcept {
    size_t flat = 0;
    for (int64_t i3 = 0; i3 < ids->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < ids->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < ids->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < ids->ne[0]; ++i0) {
                    const size_t off = static_cast<size_t>(i0) * ids->nb[0] +
                                       static_cast<size_t>(i1) * ids->nb[1] +
                                       static_cast<size_t>(i2) * ids->nb[2] +
                                       static_cast<size_t>(i3) * ids->nb[3];
                    int32_t id = 0;
                    std::memcpy(&id, static_cast<const char *>(ids->data) + off, sizeof(id));
                    fn(id, flat++);
                }
            }
        }
    }
}

// True when at least one element of `ids` selects a row outside [0, n_rows),
// i.e. the CPU would index out of bounds if handed this tensor.
bool ids_need_rewrite(const struct ggml_tensor * ids, int64_t n_rows) noexcept {
    bool need = false;
    for_each_id(ids, [&](int32_t id, size_t) noexcept {
        need = need || !id_in_range(id, n_rows);
    });
    return need;
}

// Turns a plain data tensor into a private host-backed copy of `src`, so the CPU
// reads our storage and never treats it as a graph node (no op, no srcs, no
// backend allocation).
inline void make_host_copy(struct ggml_tensor * dst, const struct ggml_tensor * src, void * data) noexcept {
    *dst = *src;
    dst->data      = data;
    dst->buffer    = nullptr;
    dst->extra     = nullptr;
    dst->view_src  = nullptr;
    dst->view_offs = 0;
    dst->op        = GGML_OP_NONE;
    dst->flags     = 0;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        dst->src[i] = nullptr;
    }
}

// Rewrites an ids tensor into contiguous private storage in `values` and points
// `out_ids` at it, sending every id outside [0, n_rows) to `substitute`. The copy
// keeps the original ne[] so the consumer reads the same element count.
bool shadow_ids(std::vector<int32_t> & values, struct ggml_tensor * out_ids,
                const struct ggml_tensor * ids, int64_t n_rows, int32_t substitute) {
    const size_t n_elems = static_cast<size_t>(ggml_nelements(ids));
    if (n_elems == 0) {
        return false;
    }
    values.assign(n_elems, 0);
    for_each_id(ids, [&](int32_t id, size_t flat) noexcept {
        if (flat < values.size()) {
            values[flat] = id_in_range(id, n_rows) ? id : substitute;
        }
    });

    make_host_copy(out_ids, ids, values.data());
    out_ids->nb[0] = sizeof(int32_t);
    out_ids->nb[1] = out_ids->nb[0] * static_cast<size_t>(ids->ne[0]);
    out_ids->nb[2] = out_ids->nb[1] * static_cast<size_t>(ids->ne[1]);
    out_ids->nb[3] = out_ids->nb[2] * static_cast<size_t>(ids->ne[2]);
    return true;
}

} // namespace

// MUL_MAT_ID substitutes expert 0 for every id outside [0, n_expert). The result
// is a placeholder for those slots: the caller must zero the dst rows they select
// right after the compute (needs_post_zero()).
bool XdnaCpuIdPatcher::shadow_mul_mat_id(Shadow & sh, const struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * ids  = node->src[2];
    if (src0 == nullptr || src0->ne[2] <= 0) {
        return false;
    }
    return shadow_ids(sh.values, &sh.ids, ids, src0->ne[2], 0);
}

// An ADD_ID shadow appends one all-zero bias row at index n_rows and redirects
// every out-of-range id there, so `src0 + 0` reproduces the copy-src0 contract
// exactly. Nothing else in the bias is touched, so a future post-pass only has to
// keep that row zero.
bool XdnaCpuIdPatcher::shadow_add_id(Shadow & sh, const struct ggml_tensor * node) {
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    const struct ggml_tensor * ids  = node->src[2];
    if (src0 == nullptr || src1 == nullptr || src1->data == nullptr) {
        return false;
    }
    // The reference CPU implements ADD_ID for F32 only and assumes a contiguous
    // bias row: ne0 elements of sizeof(float) starting at src1 + id*nb[1].
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        src1->nb[0] != sizeof(float)) {
        return false;
    }
    const int64_t n_bias  = src1->ne[0];
    const int64_t n_rows  = src1->ne[1];
    if (n_bias <= 0 || n_rows <= 0) {
        return false;
    }
    // Shapes ggml_add_id itself guarantees; a shadow must not assume them.
    if (n_bias != src0->ne[0] || ids->ne[0] != src0->ne[1] || ids->ne[1] != src0->ne[2]) {
        return false;
    }
    // The minted id n_rows must stay inside the CPU's `i11 < src1->ne[1]` check.
    if (n_rows >= std::numeric_limits<int32_t>::max()) {
        return false;
    }

    sh.bias.assign(static_cast<size_t>(n_bias) * static_cast<size_t>(n_rows + 1), 0.0f);
    for (int64_t row = 0; row < n_rows; ++row) {
        const char * srow = static_cast<const char *>(src1->data) +
                            row * static_cast<int64_t>(src1->nb[1]);
        std::memcpy(sh.bias.data() + static_cast<size_t>(row) * static_cast<size_t>(n_bias), srow,
                    static_cast<size_t>(n_bias) * sizeof(float));
    }
    // The appended row stays all-zero, so the CPU computes src0 + 0 for an unused
    // slot, which is exactly ADD_ID's copy-src0 contract.
    if (!shadow_ids(sh.values, &sh.ids, ids, n_rows, static_cast<int32_t>(n_rows))) {
        return false;
    }

    // One row per expert plus the appended zero row.
    make_host_copy(&sh.bias_t, src1, sh.bias.data());
    sh.bias_t.ne[1] = n_rows + 1;
    sh.bias_t.nb[0] = sizeof(float);
    sh.bias_t.nb[1] = sh.bias_t.nb[0] * static_cast<size_t>(n_bias);
    sh.bias_t.nb[2] = sh.bias_t.nb[1] * static_cast<size_t>(n_rows + 1);
    sh.bias_t.nb[3] = sh.bias_t.nb[2];
    return true;
}

bool XdnaCpuIdPatcher::prepare(struct ggml_tensor * node) {
    shadow_.reset();
    patched_ = nullptr;
    plain_   = node;
    if (node == nullptr) {
        return true;
    }
    if (node->op != GGML_OP_MUL_MAT_ID && node->op != GGML_OP_ADD_ID) {
        return true; // not an id consumer: nothing to rewrite
    }
    // Both id ops carry their ids in src[2]; ggml asserts I32. A non-I32 or
    // missing ids tensor cannot be bounded, so the node must not be dispatched.
    const struct ggml_tensor * ids  = node->src[2];
    const struct ggml_tensor * src0 = node->src[0];
    const struct ggml_tensor * src1 = node->src[1];
    if (!ids_valid(ids) || src0 == nullptr) {
        return false;
    }
    const bool    is_add = node->op == GGML_OP_ADD_ID;
    // The row count the CPU bounds an id against: n_expert for a MUL_MAT_ID row
    // table, one row per expert for an ADD_ID bias.
    const int64_t n_rows = is_add ? (src1 != nullptr ? src1->ne[1] : 0) : src0->ne[2];
    if (n_rows <= 0) {
        return false;
    }
    // Live ids: the caller must already have computed every earlier node.
    if (!ids_need_rewrite(ids, n_rows)) {
        return true; // only in-range ids: dispatch the original node unchanged
    }

    shadow_ = std::make_unique<Shadow>();
    const bool ok = is_add ? shadow_add_id(*shadow_, node) : shadow_mul_mat_id(*shadow_, node);
    if (!ok) {
        shadow_.reset();
        return false; // needs a rewrite this class cannot express: fail the compute
    }
    shadow_->node = *node;
    // Keep src[0] and (MUL_MAT_ID) src[1] pointing at the real operands, but drop
    // any view identity so the CPU never walks back into the original tensor, and
    // point the rewritten operands at the private copies.
    shadow_->node.view_src  = nullptr;
    shadow_->node.view_offs = 0;
    shadow_->node.src[2] = &shadow_->ids;
    if (is_add) {
        shadow_->node.src[1] = &shadow_->bias_t;
    }
    shadow_->node.flags |= GGML_TENSOR_FLAG_COMPUTE;
    patched_ = node;
    return true;
}

void XdnaCpuIdPatcher::zero_skipped_rows() const {
    // A patched ADD_ID already produced the exact copy-src0 result; zeroing its
    // rows would erase a valid output.
    if (!needs_post_zero()) {
        return;
    }
    // patched_ is the ORIGINAL node, whose src[2] is the live ids tensor (the
    // shadow's src[2] is the substituted copy). Reading the live ids is what makes
    // the skipped rows exactly the ones this graph selected.
    zero_skipped_mul_mat_id_rows(patched_, true, true);
}
#endif // !GGML_XDNA_CPU_ACCEPTS_NEG_IDS

} // namespace xdna
