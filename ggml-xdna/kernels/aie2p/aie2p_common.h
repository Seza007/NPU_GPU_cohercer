#pragma once

// ============================================================================
// ggml-xdna AIE2P Dual-Target Microkernel Header (Peano AIE2P + Host C++20)
// ============================================================================
// Compiles cleanly under:
//   1. Peano LLVM-AIE (`clang++ --target=aie2p-none-unknown-elf`), using native
//      `<aie_api/aie.hpp>`, `aie::vector`, `aie::mmul<8,8,8,bf16,bf16,accfloat>`,
//      and `chess_prepare_for_pipelining`.
//   2. Standard host C++20 GCC/Clang, using a bit-accurate compatibility shim
//      for `bfloat16`, `aie::vector`, `aie::transpose`, and `aie::mmul<8,8,8>`.
//
// Tile geometry (plan_ggml_xdna.md R-5):
//   m_core = 64 (or 32 for XGEMM-S), k_core = 64, n_core = 32
//   Double-buffered A (16 KB) + B (<= 13.4 KB) + scratch B_T (4 KB) + C (16 KB)
//   Total <= 49.5 KB < 64 KB AIE2P core L1 SRAM.
// ============================================================================

#include <cstddef>
#include <cstdint>

#if defined(__AIEARCH__) || defined(__AIENGINE__)
#define XDNA_AIE2P_TARGET 1
#include <aie_api/aie.hpp>
#else
#define XDNA_AIE2P_TARGET 0
#include <cstring>
#include <cmath>
#endif

// ============================================================================
// Tile Constants & Native GGUF Block Layout Constants
// ============================================================================
constexpr int XDNA_AIE_M_CORE   = 64;
constexpr int XDNA_AIE_M_CORE_S = 32;
constexpr int XDNA_AIE_K_CORE   = 64;
constexpr int XDNA_AIE_N_CORE   = 32;

constexpr int XDNA_AIE_MMUL_M   = 8;
constexpr int XDNA_AIE_MMUL_K   = 8;
constexpr int XDNA_AIE_MMUL_N   = 8;

constexpr int XDNA_QK_K         = 256;
constexpr int XDNA_QK8_0        = 32;
constexpr int XDNA_QK4_0        = 32;

constexpr int XDNA_Q4K_BLOCK_BYTES = 144; // 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)
constexpr int XDNA_Q5K_BLOCK_BYTES = 176; // 2 (d) + 2 (dmin) + 12 (scales) + 32 (qh) + 128 (qs)
constexpr int XDNA_Q6K_BLOCK_BYTES = 210; // 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)
constexpr int XDNA_Q80_BLOCK_BYTES = 34;  // 2 (d) + 32 (qs)
constexpr int XDNA_Q40_BLOCK_BYTES = 18;  // 2 (d) + 16 (qs)

// Native GGUF block structs (byte-exact match with llama.cpp ggml-common.h)
struct xdna_block_q4_K {
    uint16_t d;          // FP16 super-block scale
    uint16_t dmin;       // FP16 super-block min scale
    uint8_t  scales[12]; // 6-bit packed scales and mins
    uint8_t  qs[128];    // 4-bit unsigned quants (low/high nibbles)
};
static_assert(sizeof(xdna_block_q4_K) == XDNA_Q4K_BLOCK_BYTES, "xdna_block_q4_K size mismatch");
static_assert(offsetof(xdna_block_q4_K, scales) == 4, "xdna_block_q4_K scales offset mismatch");
static_assert(offsetof(xdna_block_q4_K, qs) == 16, "xdna_block_q4_K qs offset mismatch");

struct xdna_block_q5_K {
    uint16_t d;          // FP16 super-block scale
    uint16_t dmin;       // FP16 super-block min scale
    uint8_t  scales[12]; // 6-bit packed scales and mins (same packing as Q4_K)
    uint8_t  qh[32];     // 5th bit of each quant (bit j of qh[l] -> 32-weight group j)
    uint8_t  qs[128];    // low 4 bits (low nibble = weights 0..31, high = 32..63 per 64-chunk)
};
static_assert(sizeof(xdna_block_q5_K) == XDNA_Q5K_BLOCK_BYTES, "xdna_block_q5_K size mismatch");
static_assert(offsetof(xdna_block_q5_K, qh) == 16, "xdna_block_q5_K qh offset mismatch");
static_assert(offsetof(xdna_block_q5_K, qs) == 48, "xdna_block_q5_K qs offset mismatch");

struct xdna_block_q6_K {
    uint8_t  ql[128];    // lower 4 bits of quants
    uint8_t  qh[64];     // upper 2 bits of quants
    int8_t   scales[16]; // 8-bit signed sub-block scales (per 16 elements)
    uint16_t d;          // FP16 super-block scale
};
static_assert(sizeof(xdna_block_q6_K) == XDNA_Q6K_BLOCK_BYTES, "xdna_block_q6_K size mismatch");
static_assert(offsetof(xdna_block_q6_K, qh) == 128, "xdna_block_q6_K qh offset mismatch");
static_assert(offsetof(xdna_block_q6_K, scales) == 192, "xdna_block_q6_K scales offset mismatch");
static_assert(offsetof(xdna_block_q6_K, d) == 208, "xdna_block_q6_K d offset mismatch");

struct xdna_block_q8_0 {
    uint16_t d;          // FP16 delta
    int8_t   qs[32];     // signed 8-bit quants
};
static_assert(sizeof(xdna_block_q8_0) == XDNA_Q80_BLOCK_BYTES, "xdna_block_q8_0 size mismatch");

struct xdna_block_q4_0 {
    uint16_t d;          // FP16 delta
    uint8_t  qs[16];     // 4-bit nibbles (low -> 0..15, high -> 16..31)
};
static_assert(sizeof(xdna_block_q4_0) == XDNA_Q40_BLOCK_BYTES, "xdna_block_q4_0 size mismatch");

// ============================================================================
// Portable Unaligned Scalar Loads & IEEE-754 FP16 / BF16 Conversions
// ============================================================================
static inline uint16_t xdna_load_u16_unaligned(const uint8_t * ptr) noexcept {
    uint16_t v;
    __builtin_memcpy(&v, ptr, sizeof(v));
    return v;
}

static inline float xdna_fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x03FFu;
    uint32_t       f_bits;

    if (exp == 0u) {
        if (mant == 0u) {
            f_bits = sign;
        } else {
            int32_t e = 1;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03FFu;
            f_bits = sign | (static_cast<uint32_t>(e + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        f_bits = sign | 0x7F800000u | (mant << 13);
    } else {
        f_bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }

    float out;
    __builtin_memcpy(&out, &f_bits, sizeof(out));
    return out;
}

// Round-to-nearest-even FP32 -> BF16 (matches AIE2P hardware & AVX-512 vcvtneps2bf16)
static inline uint16_t xdna_fp32_to_bf16_bits(float x) noexcept {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x00007FFFu + lsb) >> 16);
}

static inline float xdna_bf16_bits_to_fp32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float out;
    __builtin_memcpy(&out, &u, sizeof(out));
    return out;
}

// ============================================================================
// Target-Specific Macros & Host AIE-API Compatibility Shim
// ============================================================================
#if XDNA_AIE2P_TARGET

#define XDNA_RESTRICT __restrict
#define XDNA_PIPELINE chess_prepare_for_pipelining
#define XDNA_LOOP_RANGE(mn, mx) chess_loop_range(mn, mx)

#else // Host C++20 verification shim

#define XDNA_RESTRICT __restrict
#ifndef chess_prepare_for_pipelining
#define chess_prepare_for_pipelining
#endif
#ifndef chess_loop_range
#define chess_loop_range(mn, mx)
#endif
#define XDNA_PIPELINE
#define XDNA_LOOP_RANGE(mn, mx)

struct bfloat16 {
    uint16_t bits;

    bfloat16() = default;
    explicit constexpr bfloat16(uint16_t raw_bits, int /*tag*/) noexcept : bits(raw_bits) {}
    bfloat16(float f) noexcept : bits(xdna_fp32_to_bf16_bits(f)) {}

    operator float() const noexcept {
        return xdna_bf16_bits_to_fp32(bits);
    }

    static constexpr bfloat16 from_bits(uint16_t raw_bits) noexcept {
        return bfloat16(raw_bits, 0);
    }
};
static_assert(sizeof(bfloat16) == 2, "Host bfloat16 must be 16 bits");

struct accfloat {};

namespace aie {

template <typename T, unsigned Elems>
struct vector {
    T data[Elems];

    constexpr T get(unsigned i) const noexcept { return data[i]; }
    constexpr T & operator[](unsigned i) noexcept { return data[i]; }
    constexpr const T & operator[](unsigned i) const noexcept { return data[i]; }

    template <unsigned SubElems>
    vector<T, SubElems> extract(unsigned idx) const noexcept {
        static_assert(Elems % SubElems == 0, "SubElems must divide Elems");
        vector<T, SubElems> out;
        const unsigned base = idx * SubElems;
        for (unsigned i = 0; i < SubElems; ++i) {
            out.data[i] = data[base + i];
        }
        return out;
    }

    template <unsigned SubElems>
    vector & insert(unsigned idx, const vector<T, SubElems> & sub) noexcept {
        static_assert(Elems % SubElems == 0, "SubElems must divide Elems");
        const unsigned base = idx * SubElems;
        for (unsigned i = 0; i < SubElems; ++i) {
            data[base + i] = sub.data[i];
        }
        return *this;
    }
};

template <unsigned Elems, typename T>
static inline vector<T, Elems> load_v(const T * ptr) noexcept {
    vector<T, Elems> out;
    std::memcpy(out.data, ptr, Elems * sizeof(T));
    return out;
}

template <unsigned Elems, typename T>
static inline vector<T, Elems> load_unaligned_v(const T * ptr) noexcept {
    vector<T, Elems> out;
    std::memcpy(out.data, ptr, Elems * sizeof(T));
    return out;
}

template <typename T, unsigned Elems>
static inline void store_v(T * ptr, const vector<T, Elems> & v) noexcept {
    std::memcpy(ptr, v.data, Elems * sizeof(T));
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> broadcast(T val) noexcept {
    vector<T, Elems> out;
    for (unsigned i = 0; i < Elems; ++i) {
        out.data[i] = val;
    }
    return out;
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> zeros() noexcept {
    return broadcast<T, Elems>(static_cast<T>(0));
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> bit_and(const vector<T, Elems> & v, T mask) noexcept {
    vector<T, Elems> out;
    for (unsigned i = 0; i < Elems; ++i) {
        out.data[i] = static_cast<T>(v.data[i] & mask);
    }
    return out;
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> add(const vector<T, Elems> & a, const vector<T, Elems> & b) noexcept {
    vector<T, Elems> out;
    for (unsigned i = 0; i < Elems; ++i) {
        out.data[i] = a.data[i] + b.data[i];
    }
    return out;
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> sub(const vector<T, Elems> & a, const vector<T, Elems> & b) noexcept {
    vector<T, Elems> out;
    for (unsigned i = 0; i < Elems; ++i) {
        out.data[i] = a.data[i] - b.data[i];
    }
    return out;
}

template <typename T, unsigned Elems>
static inline vector<T, Elems> transpose(const vector<T, Elems> & v, unsigned row, unsigned col) noexcept {
    vector<T, Elems> out;
    for (unsigned r = 0; r < row; ++r) {
        for (unsigned c = 0; c < col; ++c) {
            out.data[c * row + r] = v.data[r * col + c];
        }
    }
    return out;
}

// Host aie::mmul<M, K, N, TypeA, TypeB, AccumTag>:
// Computes C[M, N] (+)= A[M, K] * B[K, N] in FP32 accumulation.
template <unsigned M, unsigned K, unsigned N, typename TypeA, typename TypeB, typename AccumTag = accfloat>
struct mmul {
    float acc[M * N];

    mmul() noexcept {
        for (unsigned i = 0; i < M * N; ++i) {
            acc[i] = 0.0f;
        }
    }

    explicit mmul(const vector<float, M * N> & init) noexcept {
        from_vector(init);
    }

    void from_vector(const vector<float, M * N> & init) noexcept {
        for (unsigned i = 0; i < M * N; ++i) {
            acc[i] = init.data[i];
        }
    }

    void mul(const vector<TypeA, M * K> & A, const vector<TypeB, K * N> & B) noexcept {
        for (unsigned i = 0; i < M; ++i) {
            for (unsigned j = 0; j < N; ++j) {
                float sum = 0.0f;
                for (unsigned k = 0; k < K; ++k) {
                    sum += static_cast<float>(A.data[i * K + k]) *
                           static_cast<float>(B.data[k * N + j]);
                }
                acc[i * N + j] = sum;
            }
        }
    }

    void mac(const vector<TypeA, M * K> & A, const vector<TypeB, K * N> & B) noexcept {
        for (unsigned i = 0; i < M; ++i) {
            for (unsigned j = 0; j < N; ++j) {
                float sum = acc[i * N + j];
                for (unsigned k = 0; k < K; ++k) {
                    sum += static_cast<float>(A.data[i * K + k]) *
                           static_cast<float>(B.data[k * N + j]);
                }
                acc[i * N + j] = sum;
            }
        }
    }

    template <typename OutT = float>
    vector<OutT, M * N> to_vector() const noexcept {
        vector<OutT, M * N> out;
        for (unsigned i = 0; i < M * N; ++i) {
            out.data[i] = static_cast<OutT>(acc[i]);
        }
        return out;
    }
};

// aie::exp2<bfloat16>(vector<float>) : bf16-precision 2^x (device instruction `vexp2`-class).
template <typename TR = bfloat16, unsigned Elems>
static inline vector<TR, Elems> exp2(const vector<float, Elems> & v) noexcept {
    vector<TR, Elems> out;
    for (unsigned i = 0; i < Elems; ++i) {
        out.data[i] = TR(std::exp2(v.data[i]));
    }
    return out;
}

} // namespace aie

#endif // XDNA_AIE2P_TARGET

// Portable vector AND with a scalar mask (device aie::bit_and needs two vectors).
template <unsigned N>
static inline aie::vector<uint8_t, N> xdna_and_u8(const aie::vector<uint8_t, N> & v, uint8_t mask) noexcept {
#if XDNA_AIE2P_TARGET
    return aie::bit_and(v, aie::broadcast<uint8_t, N>(mask));
#else
    return aie::bit_and(v, mask);
#endif
}

// Load 32 bytes from a 16-byte-aligned address as one 256-bit vector.
// Peano aie_api `load_unaligned_v` returned data truncated to the 32-byte boundary on
// real AIE2P silicon (mlir-aie 1.4.5 + llvm-aie 22), so kernels use 16B-aligned loads
// (two 128-bit loads joined) wherever the DMA layout guarantees 16-byte alignment.
static inline aie::vector<uint8_t, 32> xdna_load_u8x32_a16(const uint8_t * p) noexcept {
#if XDNA_AIE2P_TARGET
    aie::vector<uint8_t, 32> v;
    v.insert(0, aie::load_v<16>(p));
    v.insert(1, aie::load_v<16>(p + 16));
    return v;
#else
    return aie::load_unaligned_v<32>(p);
#endif
}

// Select round-to-nearest-EVEN for accumulator -> BF16 conversions (plan R-5: never RTZ/floor).
// Measured on real AIE2P silicon: without this the default mode is NOT RNE (49% of dequantized
// BF16 weights differed from the RNE reference). Cheap (a status-register write): call it at the
// top of every kernel entry point that converts to BF16.
static inline void xdna_set_rne() noexcept {
#if XDNA_AIE2P_TARGET
    aie::set_rounding(aie::rounding_mode::conv_even);
#endif
}

// ============================================================================
// Portable Dual-Target Vector Conversion & FMA Primitives
// ============================================================================
template <unsigned N>
static inline aie::vector<float, N> xdna_u8_vec_to_f32(const aie::vector<uint8_t, N> & v) noexcept {
#if XDNA_AIE2P_TARGET
    return aie::to_float(aie::vector_cast<int16_t>(aie::unpack(v)));
#else
    aie::vector<float, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = static_cast<float>(v[i]);
    }
    return out;
#endif
}

template <unsigned N>
static inline aie::vector<float, N> xdna_i8_vec_to_f32(const aie::vector<int8_t, N> & v) noexcept {
#if XDNA_AIE2P_TARGET
    return aie::to_float(aie::unpack(v));
#else
    aie::vector<float, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = static_cast<float>(v[i]);
    }
    return out;
#endif
}

template <unsigned N>
static inline aie::vector<float, N> xdna_vec_mul_f32(const aie::vector<float, N> & x, float scale) noexcept {
#if XDNA_AIE2P_TARGET
    aie::accum<accfloat, N> acc = aie::mul(x, scale);
    return acc.template to_vector<float>();
#else
    aie::vector<float, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = x[i] * scale;
    }
    return out;
#endif
}

template <unsigned N>
static inline aie::vector<float, N> xdna_vec_fma_f32(
    const aie::vector<float, N> & x, float scale, const aie::vector<float, N> & addend) noexcept {
#if XDNA_AIE2P_TARGET
    aie::accum<accfloat, N> acc;
    acc.from_vector(addend);
    acc = aie::mac(acc, x, scale);
    return acc.template to_vector<float>();
#else
    aie::vector<float, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = scale * x[i] + addend[i];
    }
    return out;
#endif
}

template <unsigned N>
static inline aie::vector<bfloat16, N> xdna_vec_mul_bf16(
    const aie::vector<float, N> & x, float scale) noexcept {
#if XDNA_AIE2P_TARGET
    aie::accum<accfloat, N> acc = aie::mul(x, scale);
    return acc.template to_vector<bfloat16>();
#else
    aie::vector<bfloat16, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = bfloat16(x[i] * scale);
    }
    return out;
#endif
}

template <unsigned N>
static inline aie::vector<bfloat16, N> xdna_vec_fma_bf16(
    const aie::vector<float, N> & x, float scale, float bias) noexcept {
#if XDNA_AIE2P_TARGET
    aie::accum<accfloat, N> acc;
    acc.from_vector(aie::broadcast<float, N>(bias));
    acc = aie::mac(acc, x, scale);
    return acc.template to_vector<bfloat16>();
#else
    aie::vector<bfloat16, N> out;
    for (unsigned i = 0; i < N; ++i) {
        out[i] = bfloat16(std::fmaf(scale, x[i], bias));   // single-rounded, like the accfloat MAC
    }
    return out;
#endif
}

// ============================================================================
// Shared 4x8 / 8x8 Block Load & Store Helpers (Explicitly Unrolled)
// ============================================================================
// Explicit unrolling is critical under Peano (llvm-aie 22): a runtime `for (r=0..7)`
// around `v.insert(r, ...)` / `v.extract<8>(r)` emits 5 switch jump tables and
// destroys hardware-loop pipelining (25x slowdown measured on Krackan 1 silicon).
static inline aie::vector<bfloat16, 32> xdna_load_bf16_4x8(
    const bfloat16 * XDNA_RESTRICT base, int stride) noexcept {
    aie::vector<bfloat16, 32> v;
    v.insert(0, aie::load_v<8>(base + 0 * stride));
    v.insert(1, aie::load_v<8>(base + 1 * stride));
    v.insert(2, aie::load_v<8>(base + 2 * stride));
    v.insert(3, aie::load_v<8>(base + 3 * stride));
    return v;
}

static inline aie::vector<float, 32> xdna_load_f32_4x8(
    const float * XDNA_RESTRICT base, int stride) noexcept {
    aie::vector<float, 32> v;
    v.insert(0, aie::load_v<8>(base + 0 * stride));
    v.insert(1, aie::load_v<8>(base + 1 * stride));
    v.insert(2, aie::load_v<8>(base + 2 * stride));
    v.insert(3, aie::load_v<8>(base + 3 * stride));
    return v;
}

static inline void xdna_store_f32_4x8(
    float * XDNA_RESTRICT base, int stride, const aie::vector<float, 32> & v) noexcept {
    aie::store_v(base + 0 * stride, v.template extract<8>(0));
    aie::store_v(base + 1 * stride, v.template extract<8>(1));
    aie::store_v(base + 2 * stride, v.template extract<8>(2));
    aie::store_v(base + 3 * stride, v.template extract<8>(3));
}

static inline aie::vector<bfloat16, 64> xdna_load_bf16_8x8(
    const bfloat16 * XDNA_RESTRICT base, int stride) noexcept {
    aie::vector<bfloat16, 64> v;
    v.insert(0, aie::load_v<8>(base + 0 * stride));
    v.insert(1, aie::load_v<8>(base + 1 * stride));
    v.insert(2, aie::load_v<8>(base + 2 * stride));
    v.insert(3, aie::load_v<8>(base + 3 * stride));
    v.insert(4, aie::load_v<8>(base + 4 * stride));
    v.insert(5, aie::load_v<8>(base + 5 * stride));
    v.insert(6, aie::load_v<8>(base + 6 * stride));
    v.insert(7, aie::load_v<8>(base + 7 * stride));
    return v;
}

static inline aie::vector<float, 64> xdna_load_f32_8x8(
    const float * XDNA_RESTRICT base, int stride) noexcept {
    aie::vector<float, 64> v;
    v.insert(0, aie::load_v<8>(base + 0 * stride));
    v.insert(1, aie::load_v<8>(base + 1 * stride));
    v.insert(2, aie::load_v<8>(base + 2 * stride));
    v.insert(3, aie::load_v<8>(base + 3 * stride));
    v.insert(4, aie::load_v<8>(base + 4 * stride));
    v.insert(5, aie::load_v<8>(base + 5 * stride));
    v.insert(6, aie::load_v<8>(base + 6 * stride));
    v.insert(7, aie::load_v<8>(base + 7 * stride));
    return v;
}

static inline void xdna_store_f32_8x8(
    float * XDNA_RESTRICT base, int stride, const aie::vector<float, 64> & v) noexcept {
    aie::store_v(base + 0 * stride, v.template extract<8>(0));
    aie::store_v(base + 1 * stride, v.template extract<8>(1));
    aie::store_v(base + 2 * stride, v.template extract<8>(2));
    aie::store_v(base + 3 * stride, v.template extract<8>(3));
    aie::store_v(base + 4 * stride, v.template extract<8>(4));
    aie::store_v(base + 5 * stride, v.template extract<8>(5));
    aie::store_v(base + 6 * stride, v.template extract<8>(6));
    aie::store_v(base + 7 * stride, v.template extract<8>(7));
}

static inline void xdna_store_bf16_8x8(
    bfloat16 * XDNA_RESTRICT base, int stride, const aie::vector<bfloat16, 64> & v) noexcept {
    aie::store_v(base + 0 * stride, v.template extract<8>(0));
    aie::store_v(base + 1 * stride, v.template extract<8>(1));
    aie::store_v(base + 2 * stride, v.template extract<8>(2));
    aie::store_v(base + 3 * stride, v.template extract<8>(3));
    aie::store_v(base + 4 * stride, v.template extract<8>(4));
    aie::store_v(base + 5 * stride, v.template extract<8>(5));
    aie::store_v(base + 6 * stride, v.template extract<8>(6));
    aie::store_v(base + 7 * stride, v.template extract<8>(7));
}

// Store 8 rows x 64 columns of dequantized BF16 weights (`rows_bf16[8][64]`, layout [n_local, k])
// transposed into `B_out[64, N_STRIDE]` (layout [k, n]) at columns `[n_blk*8 .. n_blk*8 + 7]`.
template <int N_STRIDE = XDNA_AIE_N_CORE>
static inline void xdna_transpose_store_8x64(
    const bfloat16 (&rows_bf16)[8][64],
    bfloat16 * XDNA_RESTRICT B_out,
    int n_blk) noexcept {
    const int n_col_off = n_blk * 8;
    for (int k8 = 0; k8 < 8; ++k8)
        XDNA_PIPELINE
        XDNA_LOOP_RANGE(8, 8)
    {
        const int ko = k8 * 8;
        aie::vector<bfloat16, 64> blk_nk;
        blk_nk.insert(0, aie::load_v<8>(&rows_bf16[0][ko]));
        blk_nk.insert(1, aie::load_v<8>(&rows_bf16[1][ko]));
        blk_nk.insert(2, aie::load_v<8>(&rows_bf16[2][ko]));
        blk_nk.insert(3, aie::load_v<8>(&rows_bf16[3][ko]));
        blk_nk.insert(4, aie::load_v<8>(&rows_bf16[4][ko]));
        blk_nk.insert(5, aie::load_v<8>(&rows_bf16[5][ko]));
        blk_nk.insert(6, aie::load_v<8>(&rows_bf16[6][ko]));
        blk_nk.insert(7, aie::load_v<8>(&rows_bf16[7][ko]));
        const aie::vector<bfloat16, 64> blk_kn = aie::transpose(blk_nk, 8, 8);
        xdna_store_bf16_8x8(B_out + ko * N_STRIDE + n_col_off, N_STRIDE, blk_kn);
    }
}

static inline void xdna_transpose_store_8x64_to_64x32(
    const bfloat16 (&rows_bf16)[8][64],
    bfloat16 * XDNA_RESTRICT B_out_64x32,
    int n_blk) noexcept {
    xdna_transpose_store_8x64<XDNA_AIE_N_CORE>(rows_bf16, B_out_64x32, n_blk);
}

// ============================================================================
// Core BF16 GEMM (Row-Major NT: C[M, 32] += A[M, 64] * B_nk[32, 64]^T)
// ============================================================================
// Uses native zero-spill aie::mmul<4,8,8,bfloat16,bfloat16,accfloat> (1 cm reg
// per accumulator => 2x2 register tile fits in 2 dm regs with zero stack spills).
template <int M_CORE>
static inline void xdna_xgemm_bf16_nt_core(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B_nk,
    float * XDNA_RESTRICT          C) noexcept {
    static_assert(M_CORE == 64 || M_CORE == 32, "M_CORE must be 64 (XGEMM-L) or 32 (XGEMM-S)");
    using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;
    constexpr int M_PAIRS = M_CORE / 8;

    for (int m2 = 0; m2 < M_PAIRS; ++m2) {
        const bfloat16 * pA0_row = A + (m2 * 8 + 0) * XDNA_AIE_K_CORE;
        const bfloat16 * pA1_row = A + (m2 * 8 + 4) * XDNA_AIE_K_CORE;
        float * pC0_row = C + (m2 * 8 + 0) * XDNA_AIE_N_CORE;
        float * pC1_row = C + (m2 * 8 + 4) * XDNA_AIE_N_CORE;

        for (int n2 = 0; n2 < 2; ++n2) {
            const int n_off = n2 * 16;
            MMUL c00(xdna_load_f32_4x8(pC0_row + n_off + 0, XDNA_AIE_N_CORE));
            MMUL c01(xdna_load_f32_4x8(pC0_row + n_off + 8, XDNA_AIE_N_CORE));
            MMUL c10(xdna_load_f32_4x8(pC1_row + n_off + 0, XDNA_AIE_N_CORE));
            MMUL c11(xdna_load_f32_4x8(pC1_row + n_off + 8, XDNA_AIE_N_CORE));

            for (int k8 = 0; k8 < 8; ++k8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(8, 8)
            {
                const int k_off = k8 * 8;
                const aie::vector<bfloat16, 32> va0 = xdna_load_bf16_4x8(pA0_row + k_off, XDNA_AIE_K_CORE);
                const aie::vector<bfloat16, 32> va1 = xdna_load_bf16_4x8(pA1_row + k_off, XDNA_AIE_K_CORE);
                const aie::vector<bfloat16, 64> vb0 = aie::transpose(
                    xdna_load_bf16_8x8(B_nk + (n_off + 0) * XDNA_AIE_K_CORE + k_off, XDNA_AIE_K_CORE), 8, 8);
                const aie::vector<bfloat16, 64> vb1 = aie::transpose(
                    xdna_load_bf16_8x8(B_nk + (n_off + 8) * XDNA_AIE_K_CORE + k_off, XDNA_AIE_K_CORE), 8, 8);

                c00.mac(va0, vb0);
                c01.mac(va0, vb1);
                c10.mac(va1, vb0);
                c11.mac(va1, vb1);
            }

            xdna_store_f32_4x8(pC0_row + n_off + 0, XDNA_AIE_N_CORE, c00.template to_vector<float>());
            xdna_store_f32_4x8(pC0_row + n_off + 8, XDNA_AIE_N_CORE, c01.template to_vector<float>());
            xdna_store_f32_4x8(pC1_row + n_off + 0, XDNA_AIE_N_CORE, c10.template to_vector<float>());
            xdna_store_f32_4x8(pC1_row + n_off + 8, XDNA_AIE_N_CORE, c11.template to_vector<float>());
        }
    }
}

// ============================================================================
// Core BF16 GEMM (Row-Major NN: C[M, N_CORE] += A[M, 64] * B_kn[64, N_CORE])
// ============================================================================
// Uses native zero-spill aie::mmul<4,8,8,bfloat16,bfloat16,accfloat>.
// N_CORE in {8, 16, 24, 32} (Q6_K half-tiles use 8 or 16; others 32).
template <int M_CORE, int N_CORE = XDNA_AIE_N_CORE>
static inline void xdna_xgemm_bf16_nn_core(
    const bfloat16 * XDNA_RESTRICT A,
    const bfloat16 * XDNA_RESTRICT B_kn,
    float * XDNA_RESTRICT          C) noexcept {
    static_assert(M_CORE == 64 || M_CORE == 32, "M_CORE must be 64 (XGEMM-L) or 32 (XGEMM-S)");
    static_assert(N_CORE % 8 == 0 && N_CORE >= 8 && N_CORE <= 32, "N_CORE must be a multiple of 8 in [8, 32]");
    using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;
    constexpr int M_BLKS = M_CORE / 4;
    constexpr int N_BLKS = N_CORE / 8;

    for (int m4 = 0; m4 < M_BLKS; ++m4) {
        float * pC_row = C + (m4 * 4) * N_CORE;
        MMUL cc[N_BLKS] = {};
        for (int nb = 0; nb < N_BLKS; ++nb) {
            cc[nb] = MMUL(xdna_load_f32_4x8(pC_row + nb * 8, N_CORE));
        }

        const bfloat16 * pA_row = A + (m4 * 4) * XDNA_AIE_K_CORE;

        for (int k8 = 0; k8 < 8; ++k8)
            XDNA_PIPELINE
            XDNA_LOOP_RANGE(8, 8)
        {
            const aie::vector<bfloat16, 32> a_blk = xdna_load_bf16_4x8(pA_row + k8 * 8, XDNA_AIE_K_CORE);
            const bfloat16 * pB_row = B_kn + (k8 * 8) * N_CORE;
            for (int nb = 0; nb < N_BLKS; ++nb) {
                const aie::vector<bfloat16, 64> b = xdna_load_bf16_8x8(pB_row + nb * 8, N_CORE);
                cc[nb].mac(a_blk, b);
            }
        }

        for (int nb = 0; nb < N_BLKS; ++nb) {
            xdna_store_f32_4x8(pC_row + nb * 8, N_CORE, cc[nb].template to_vector<float>());
        }
    }
}

// ============================================================================
// Hardware-DMA-Tiled Exact BF16 GEMM Cores (MemTile 4D-DMA Tiled, Zero Spills)
// ============================================================================
// Exact BF16 mmul<4,8,8> (NMSE ~ 3.8e-13 vs FP64, 2.47 TFLOPS on Krackan 1 Default):
//   A_tiled: [M_CORE/4, 8(k), 4(m), 8(k)] bf16  (each 4x8 block = 32 contiguous bf16)
//   B_tiled: [4(n),     8(k), 8(n), 8(k)] bf16  (NT) or [4(n), 8(k), 8(k), 8(n)] (NN)
//   C_tiled: [M_CORE/4, 4(n), 4(m), 8(n)] f32   (each 4x8 block = 32 contiguous f32)
template <int M_CORE>
static inline void xdna_xgemm_bf16_tiled_nt_core(
    const bfloat16 * XDNA_RESTRICT A_tiled,
    const bfloat16 * XDNA_RESTRICT B_tiled_nk,
    float * XDNA_RESTRICT          C_tiled) noexcept {
    static_assert(M_CORE == 64 || M_CORE == 32, "M_CORE must be 64 or 32");
    using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;
    constexpr int M_PAIRS = M_CORE / 8;

    for (int m2 = 0; m2 < M_PAIRS; ++m2) {
        const bfloat16 * pA0_base = A_tiled + (m2 * 2 + 0) * 256;
        const bfloat16 * pA1_base = A_tiled + (m2 * 2 + 1) * 256;

        for (int n2 = 0; n2 < 2; ++n2) {
            float * pC00 = C_tiled + ((m2 * 2 + 0) * 4 + (n2 * 2 + 0)) * 32;
            float * pC01 = pC00 + 32;
            float * pC10 = pC00 + 128;
            float * pC11 = pC00 + 160;

            MMUL c00(aie::load_v<32>(pC00));
            MMUL c01(aie::load_v<32>(pC01));
            MMUL c10(aie::load_v<32>(pC10));
            MMUL c11(aie::load_v<32>(pC11));

            const bfloat16 * pA0 = pA0_base;
            const bfloat16 * pA1 = pA1_base;
            const bfloat16 * pB0 = B_tiled_nk + (n2 * 2 + 0) * 512;
            const bfloat16 * pB1 = B_tiled_nk + (n2 * 2 + 1) * 512;

            for (int k8 = 0; k8 < 8; ++k8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(8, 8)
            {
                const aie::vector<bfloat16, 32> va0 = aie::load_v<32>(pA0);
                const aie::vector<bfloat16, 32> va1 = aie::load_v<32>(pA1);
                const aie::vector<bfloat16, 64> vb0 = aie::transpose(aie::load_v<64>(pB0), 8, 8);
                const aie::vector<bfloat16, 64> vb1 = aie::transpose(aie::load_v<64>(pB1), 8, 8);
                pA0 += 32;
                pA1 += 32;
                pB0 += 64;
                pB1 += 64;

                c00.mac(va0, vb0);
                c01.mac(va0, vb1);
                c10.mac(va1, vb0);
                c11.mac(va1, vb1);
            }

            aie::store_v(pC00, c00.template to_vector<float>());
            aie::store_v(pC01, c01.template to_vector<float>());
            aie::store_v(pC10, c10.template to_vector<float>());
            aie::store_v(pC11, c11.template to_vector<float>());
        }
    }
}

template <int M_CORE>
static inline void xdna_xgemm_bf16_tiled_nn_core(
    const bfloat16 * XDNA_RESTRICT A_tiled,
    const bfloat16 * XDNA_RESTRICT B_tiled_kn,
    float * XDNA_RESTRICT          C_tiled) noexcept {
    static_assert(M_CORE == 64 || M_CORE == 32, "M_CORE must be 64 or 32");
    using MMUL = aie::mmul<4, 8, 8, bfloat16, bfloat16, accfloat>;
    constexpr int M_PAIRS = M_CORE / 8;

    for (int m2 = 0; m2 < M_PAIRS; ++m2) {
        const bfloat16 * pA0_base = A_tiled + (m2 * 2 + 0) * 256;
        const bfloat16 * pA1_base = A_tiled + (m2 * 2 + 1) * 256;

        for (int n2 = 0; n2 < 2; ++n2) {
            float * pC00 = C_tiled + ((m2 * 2 + 0) * 4 + (n2 * 2 + 0)) * 32;
            float * pC01 = pC00 + 32;
            float * pC10 = pC00 + 128;
            float * pC11 = pC00 + 160;

            MMUL c00(aie::load_v<32>(pC00));
            MMUL c01(aie::load_v<32>(pC01));
            MMUL c10(aie::load_v<32>(pC10));
            MMUL c11(aie::load_v<32>(pC11));

            const bfloat16 * pA0 = pA0_base;
            const bfloat16 * pA1 = pA1_base;
            const bfloat16 * pB0 = B_tiled_kn + (n2 * 2 + 0) * 512;
            const bfloat16 * pB1 = B_tiled_kn + (n2 * 2 + 1) * 512;

            for (int k8 = 0; k8 < 8; ++k8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(8, 8)
            {
                const aie::vector<bfloat16, 32> va0 = aie::load_v<32>(pA0);
                const aie::vector<bfloat16, 32> va1 = aie::load_v<32>(pA1);
                const aie::vector<bfloat16, 64> vb0 = aie::load_v<64>(pB0);
                const aie::vector<bfloat16, 64> vb1 = aie::load_v<64>(pB1);
                pA0 += 32;
                pA1 += 32;
                pB0 += 64;
                pB1 += 64;

                c00.mac(va0, vb0);
                c01.mac(va0, vb1);
                c10.mac(va1, vb0);
                c11.mac(va1, vb1);
            }

            aie::store_v(pC00, c00.template to_vector<float>());
            aie::store_v(pC01, c01.template to_vector<float>());
            aie::store_v(pC10, c10.template to_vector<float>());
            aie::store_v(pC11, c11.template to_vector<float>());
        }
    }
}

// ============================================================================
// Native AIE2P BFP16 (512 MACs/cycle, mac_8x8_8x8T_conf, Zero Transpose!)
// ============================================================================
// Hardware-DMA-tiled fast-math GEMM (4.54 TFLOPS E2E / 8.61 TFLOPS compute in
// Krackan 1 Default power mode; NMSE ~ 2.4e-4 on Gaussian BF16, 8.4e-5 on Q4_K):
//   A_tiled: [M_CORE/8, 8(k), 8(m), 8(k)] bf16  (each 8x8 block = 64 contiguous bf16)
//   B_tiled: [4(n),     8(k), 8(n), 8(k)] bf16  (GGML NT layout, NO transpose needed!)
//   C_tiled: [M_CORE/8, 4(n), 8(m), 8(n)] f32   (each 8x8 block = 64 contiguous f32)
template <int M_CORE>
static inline void xdna_xgemm_bfp16_tiled_nt_core(
    const bfloat16 * XDNA_RESTRICT A_tiled,
    const bfloat16 * XDNA_RESTRICT B_tiled_nk,
    float * XDNA_RESTRICT          C_tiled) noexcept {
    static_assert(M_CORE == 64 || M_CORE == 32, "M_CORE must be 64 or 32");
    constexpr int M_PAIRS = M_CORE / 16;

    for (int m2 = 0; m2 < M_PAIRS; ++m2) {
        const bfloat16 * pA0_base = A_tiled + (m2 * 2 + 0) * 512;
        const bfloat16 * pA1_base = A_tiled + (m2 * 2 + 1) * 512;

        for (int n2 = 0; n2 < 2; ++n2) {
            float * pC00 = C_tiled + ((m2 * 2 + 0) * 4 + (n2 * 2 + 0)) * 64;
            float * pC01 = pC00 + 64;
            float * pC10 = pC00 + 256;
            float * pC11 = pC00 + 320;

#if XDNA_AIE2P_TARGET
            aie::accum<accfloat, 64> c00(aie::load_v<64>(pC00));
            aie::accum<accfloat, 64> c01(aie::load_v<64>(pC01));
            aie::accum<accfloat, 64> c10(aie::load_v<64>(pC10));
            aie::accum<accfloat, 64> c11(aie::load_v<64>(pC11));

            const bfloat16 * pA0 = pA0_base;
            const bfloat16 * pA1 = pA1_base;
            const bfloat16 * pB0 = B_tiled_nk + (n2 * 2 + 0) * 512;
            const bfloat16 * pB1 = B_tiled_nk + (n2 * 2 + 1) * 512;

            for (int k8 = 0; k8 < 8; ++k8)
                XDNA_PIPELINE
                XDNA_LOOP_RANGE(8, 8)
            {
                const v64bfp16ebs8 ba0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pA0)));
                const v64bfp16ebs8 ba1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pA1)));
                const v64bfp16ebs8 bb0 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pB0)));
                const v64bfp16ebs8 bb1 = ::to_v64bfp16ebs8(aie::accum<accfloat, 64>(aie::load_v<64>(pB1)));
                pA0 += 64; pA1 += 64; pB0 += 64; pB1 += 64;

                c00 = ::mac_8x8_8x8T_conf(ba0, bb0, c00, false, 0, 0);
                c01 = ::mac_8x8_8x8T_conf(ba0, bb1, c01, false, 0, 0);
                c10 = ::mac_8x8_8x8T_conf(ba1, bb0, c10, false, 0, 0);
                c11 = ::mac_8x8_8x8T_conf(ba1, bb1, c11, false, 0, 0);
            }

            aie::store_v(pC00, c00.template to_vector<float>());
            aie::store_v(pC01, c01.template to_vector<float>());
            aie::store_v(pC10, c10.template to_vector<float>());
            aie::store_v(pC11, c11.template to_vector<float>());
#else
            using MMUL = aie::mmul<8, 8, 8, bfloat16, bfloat16, accfloat>;
            MMUL c00(aie::load_v<64>(pC00));
            MMUL c01(aie::load_v<64>(pC01));
            MMUL c10(aie::load_v<64>(pC10));
            MMUL c11(aie::load_v<64>(pC11));
            const bfloat16 * pA0 = pA0_base;
            const bfloat16 * pA1 = pA1_base;
            const bfloat16 * pB0 = B_tiled_nk + (n2 * 2 + 0) * 512;
            const bfloat16 * pB1 = B_tiled_nk + (n2 * 2 + 1) * 512;
            for (int k8 = 0; k8 < 8; ++k8) {
                const aie::vector<bfloat16, 64> va0 = aie::load_v<64>(pA0);
                const aie::vector<bfloat16, 64> va1 = aie::load_v<64>(pA1);
                const aie::vector<bfloat16, 64> vb0 = aie::transpose(aie::load_v<64>(pB0), 8, 8);
                const aie::vector<bfloat16, 64> vb1 = aie::transpose(aie::load_v<64>(pB1), 8, 8);
                pA0 += 64; pA1 += 64; pB0 += 64; pB1 += 64;
                c00.mac(va0, vb0); c01.mac(va0, vb1);
                c10.mac(va1, vb0); c11.mac(va1, vb1);
            }
            aie::store_v(pC00, c00.template to_vector<float>());
            aie::store_v(pC01, c01.template to_vector<float>());
            aie::store_v(pC10, c10.template to_vector<float>());
            aie::store_v(pC11, c11.template to_vector<float>());
#endif
        }
    }
}
