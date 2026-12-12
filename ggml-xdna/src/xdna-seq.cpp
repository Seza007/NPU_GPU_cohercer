// ggml-xdna — Module 3: Instruction Sequencer & Static BD Checker (R-5, R-9)
//
//   * T1: on-disk instruction-stream cache / precompiled IRON artifacts
//         (<dir>/xgemm_<stem>_m<M>_n<N>_k<K>.bin + .seqmeta)
//   * T2: C++ parameterized transaction / ShimDMA BD stream generator with
//         host-side address patch points (XdnaInstPatchPoint)
//   * R-9 static hang-prevention gate: xdna_validate_inst_stream()
//
// ----------------------------------------------------------------------------
// Transaction stream format (XRT NPU2 "transaction" binary, XAie_TxnHeader v1.0)
// ----------------------------------------------------------------------------
// All values little-endian uint32 words.
//
// Header (4 words):
//   w0 = Major(1) | Minor(0) << 8 | DevGen << 16 | NumRows << 24
//   w1 = NumCols | NumMemTileRows << 8
//   w2 = NumOps
//   w3 = TxnSize (bytes, including this header)
//
// Every op starts with an XAie_OpHdr word: Op | Col << 8 | Row << 16.
//   OP_WRITE      (0)   6 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Size(=24)
//   OP_BLOCKWRITE (1)   3 words + payload : hdr, RegOff, Size(bytes incl. hdr), data...
//   OP_MASKWRITE  (3)   7 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Mask, Size(=28)
//   OP_MASKPOLL   (4)   7 words : same layout as MASKWRITE
//   OP_NOOP       (5)   1 word
//   custom ops (>=128)  2 words + payload : hdr, Size(bytes incl. hdr), payload...
//     OP_TCT       (128) payload 2 words: dir | row << 8 | col << 16,
//                                         row_num | col_num << 8 | channel << 24
//     OP_DDR_PATCH (129) payload 6 words: u64 regaddr, u64 arg_idx, u64 arg_plus
//     OP_READ_REGS (130), OP_RECORD_TIMER (131), OP_MERGE_SYNC (132): opaque payload
//     OP_XDNA_LOCK_ACQ (0xA0) / OP_XDNA_LOCK_REL (0xA1): payload 1 word:
//                                         lock_id (bits 5:0) | value (bits 15:8)
//                                         tile = (hdr.Col, hdr.Row)
//
// Register addressing (AIE-ML class, incl. AIE2P): RegOff = col << 25 | row << 20 | tile_reg.
// The ShimDMA (row 0) register map used here:
//   BD n (n = 0..15) : 0x1D000 + 0x20 * n, 8 words
//       w0 = buffer length in 32-bit words
//       w1 = base address bits 31:0
//       w2 = base address bits 60:32 (bits 28:0); bits 31:29 are BD flag bits that the
//            address patcher PRESERVES and the validator IGNORES for address purposes
//       w3 = d0 wrap (words), w4 = d1 wrap, w5 = d1 stride (words), w6 = K-blocks streamed
//            (dimension words are informational in T2 and are not validated)
//       w7 = control; bit 25 = Valid_BD
//   Task queues: S2MM_0 0x1D204, S2MM_1 0x1D20C, MM2S_0 0x1D214, MM2S_1 0x1D21C
//       value = start_bd (bits 3:0) | repeat_count (bits 23:16) | enable_token_issue (bit 31)
//
// NOTE (arch §5.4 item 7): the ShimDMA BD field bit-widths, task-queue fields and the
// lock-op encoding are PROVISIONAL until checked against aie-rt xaie_dma_aieml.c /
// AM020. Every one of them lives in the `txn` constant block below; G-SEQ settles it.
//
// Host-side address patching (R-3): each ShimDMA BD carries a template address equal to
// its byte_addend (i.e. base 0), so an unpatched template validates on its own.
// xdna_patch_sequence_addresses() writes base + addend:
//     words[lo] = full & 0xFFFFFFFF
//     words[hi] = (words[hi] & 0xE0000000) | ((full >> 32) & 0x1FFFFFFF)
// and the validator reconstructs addr = lo | (hi & 0x1FFFFFFF) << 32.
//
// ----------------------------------------------------------------------------
// mlir-aie 1.4.5 transaction format (XAie_TxnHeader v0.1, header word 0x06040100)
// ----------------------------------------------------------------------------
// Same 4-word header; DevGen must be 4 (AIE2P), NumRows 6, TxnSize == 4 * n_words.
//   OP_WRITE      (0)   6 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Size(=24)
//   OP_BLOCKWRITE (1)   4 words + payload : hdr, pad, RegOff, Size(bytes incl. hdr), data...
//   OP_MASKWRITE  (3)   7 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Mask, Size(=28)
//   OP_MASKPOLL   (4)   7 words : same layout as MASKWRITE. Parsed for diagnostics but
//                                 always rejected: amdxdna 0.10.0 fails it ("Unsupported op 4").
//   OP_TCT        (128) 4 words : hdr, Size(=16), dir | row << 8 | col << 16,
//                                 row_num << 8 | col_num << 16 | channel << 24
//   OP_DDR_PATCH  (129) 12 words: hdr, Size(=48), 4 reserved, RegAddr (u64),
//                                 ArgIdx (u64), ArgPlus (u64)
// There are no lock ops. Firmware patches each ShimDMA BD address from the XRT kernel
// argument BOs, so the host never patches these streams.
//
// ----------------------------------------------------------------------------
// T2 schedule (8 shim columns, Krackan 1)
// ----------------------------------------------------------------------------
//   for n0 in [0, N_padded) step 256:            // 32 B rows per column x 8 columns
//     for c in 0..7: B BD   (MM2S_1, lock 1): rows [n0 + 32c, +32), whole K, once
//     for m0 in [0, M_padded) step m_tile:        // m_tile = 32 iff M_padded == 32 else 64
//       A BD on column (m0 / m_tile) % 8 (MM2S_0, lock 0): m_tile x K bf16 rows
//       for c in 0..7: C BD (S2MM_0, lock 2): m_tile x 32 fp32, row pitch N_padded
// Each task: LOCK_ACQ, BLOCKWRITE BD, WRITE task-queue (token issued); retired later by
// TCT sync + LOCK_REL. At most 4 tasks (task-queue depth) are outstanding per channel;
// BD ids rotate inside a per-channel group of 4 so a BD is never rewritten in flight.
//
// Byte totals: S2MM == M_padded*N_padded*4 (C written once); MM2S == (N_padded/256)*A + B
// (A re-read once per 256-wide column group, B read once).
//
// 64-byte alignment of every byte_addend:
//   A: m0*K*2          — m0 % 32 == 0, K % 64 == 0      -> multiple of 4096
//   C: (m0*N + n0 + 32c)*4 — all terms multiples of 32  -> multiple of 128
//   B: (n0 + 32c)*row_bytes = j * (K/blck) * (32 * type_size) and n_core = 32 makes
//      32*type_size a multiple of 64 for EVERY supported type (static_asserts below):
//      BF16/F16 32*2=64, Q4_0 32*18=576=9*64, Q8_0 32*34=1088=17*64,
//      Q4_K 32*144=4608=72*64, Q5_K 32*176=5632=88*64, Q6_K 32*210=6720=105*64.
//   B rows are never split along K by address (e.g. 4 Q6_K blocks = 840 B is NOT 64B
//   aligned); K streaming is expressed through BD dimension words only.

#include "xdna_common.hpp"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdarg>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <system_error>
#include <unistd.h>

namespace xdna {

namespace {

namespace fs = std::filesystem;

// ============================================================================
// Provisional encoding constants (arch §5.4 item 7) — single source of truth
// ============================================================================
namespace txn {
constexpr uint32_t HDR_WORDS            = 4;
constexpr uint8_t  TXN_MAJOR            = 1;
constexpr uint8_t  TXN_MINOR            = 0;
constexpr uint8_t  DEV_GEN_AIE2P        = 4;   // XAIE_DEV_GEN_AIE2P
constexpr uint8_t  DEV_GEN_MIN          = 2;   // AIE-ML family (col<<25 | row<<20 addressing)
constexpr uint8_t  DEV_GEN_MAX          = 7;
constexpr uint8_t  NUM_ROWS             = 6;   // shim + memtile + 4 core rows
constexpr uint8_t  NUM_MEMTILE_ROWS     = 1;

constexpr uint8_t  OP_WRITE             = 0;
constexpr uint8_t  OP_BLOCKWRITE        = 1;
constexpr uint8_t  OP_MASKWRITE         = 3;
constexpr uint8_t  OP_MASKPOLL          = 4;
constexpr uint8_t  OP_NOOP              = 5;
constexpr uint8_t  OP_CUSTOM_BEGIN      = 128;
constexpr uint8_t  OP_TCT               = 128;
constexpr uint8_t  OP_DDR_PATCH         = 129;
constexpr uint8_t  OP_READ_REGS         = 130;
constexpr uint8_t  OP_RECORD_TIMER      = 131;
constexpr uint8_t  OP_MERGE_SYNC        = 132;
constexpr uint8_t  OP_XDNA_LOCK_ACQ     = 0xA0;
constexpr uint8_t  OP_XDNA_LOCK_REL     = 0xA1;

constexpr uint32_t WRITE_WORDS          = 6;
constexpr uint32_t MASK_WORDS           = 7;
constexpr uint32_t NOOP_WORDS           = 1;
constexpr uint32_t BLOCKWRITE_HDR_WORDS = 3;
constexpr uint32_t CUSTOM_HDR_WORDS     = 2;
constexpr uint32_t TCT_PAYLOAD_WORDS    = 2;
constexpr uint32_t DDR_PATCH_PAYLOAD    = 6;
constexpr uint32_t LOCK_PAYLOAD_WORDS   = 1;

constexpr uint32_t COL_SHIFT            = 25;
constexpr uint32_t ROW_SHIFT            = 20;
constexpr uint32_t ROW_MASK             = 0x1F;
constexpr uint32_t TILE_REG_MASK        = 0xFFFFF;

constexpr uint32_t SHIM_BD_BASE         = 0x1D000;
constexpr uint32_t SHIM_BD_STRIDE       = 0x20;
constexpr uint32_t SHIM_NUM_BDS         = 16;
constexpr uint32_t SHIM_BD_WORDS        = 8;
constexpr uint32_t BD_VALID_BIT         = 1u << 25;

// ShimDMA channel status registers (aie-rt xaiemlgbl_params.h NOC_MODULE_DMA_*_STATUS_*):
// S2MM_0 0x1D220, S2MM_1 0x1D224, MM2S_0 0x1D228, MM2S_1 0x1D22C. Hardware updates them,
// so they are the only registers a v0.1 MASKPOLL may wait on.
constexpr uint32_t SHIM_DMA_STATUS_FIRST = 0x1D220;
constexpr uint32_t SHIM_DMA_STATUS_LAST  = 0x1D22C;
constexpr uint32_t Q_S2MM_0             = 0x1D204;
constexpr uint32_t Q_S2MM_1             = 0x1D20C;
constexpr uint32_t Q_MM2S_0             = 0x1D214;
constexpr uint32_t Q_MM2S_1             = 0x1D21C;
constexpr uint32_t Q_BD_MASK            = 0xF;
constexpr uint32_t Q_REPEAT_SHIFT       = 16;
constexpr uint32_t Q_REPEAT_MASK        = 0xFF;
constexpr uint32_t Q_TOKEN_BIT          = 1u << 31;
constexpr uint32_t TASK_QUEUE_DEPTH     = 4;

constexpr uint8_t  DIR_S2MM             = 0;
constexpr uint8_t  DIR_MM2S             = 1;

constexpr uint32_t ADDR_HI_MASK         = 0x1FFFFFFFu;
constexpr uint32_t ADDR_HI_FLAGS_MASK   = 0xE0000000u;
constexpr uint64_t DMA_ADDR_ALIGN       = 64;

constexpr uint32_t MAX_LOCKS_PER_TILE   = 64;
constexpr uint32_t MAX_ROWS             = 32;

constexpr uint64_t reg_off(uint32_t col, uint32_t row, uint32_t reg) {
    return (uint64_t(col) << COL_SHIFT) | (uint64_t(row) << ROW_SHIFT) | reg;
}
} // namespace txn

// ============================================================================
// Supported weight types (R-5 kernel ladder)
// ============================================================================
struct TypeInfo {
    ggml_type   type;
    const char * stem;
    int64_t     blck;
    size_t      type_size;
    uint32_t    k_align;
};

constexpr TypeInfo k_types[] = {
    { GGML_TYPE_BF16, "bf16",   1,   2, XDNA_TILE_K },
    { GGML_TYPE_F16,  "f16",    1,   2, XDNA_TILE_K },
    { GGML_TYPE_Q4_K, "q4_k", 256, 144, XDNA_K_STEP },
    { GGML_TYPE_Q6_K, "q6_k", 256, 210, XDNA_K_STEP },
    { GGML_TYPE_Q8_0, "q8_0",  32,  34, XDNA_TILE_K },
    { GGML_TYPE_Q4_0, "q4_0",  32,  18, XDNA_TILE_K },
    { GGML_TYPE_Q5_K, "q5_k", 256, 176, XDNA_K_STEP },
};

// BF16/F16/Q4_0/Q8_0/Q4_K/Q5_K use n_core = 32; Q6_K uses n_core = 16 (L1 budget, R-5).
static_assert(XDNA_TILE_N == 32,     "n_core must stay 32 (L1 budget, R-5)");
static_assert(XDNA_TILE_N_Q6K == 16, "Q6_K n_core must be 16 (L1 budget, R-5)");
static_assert(32 * 2   == 64,       "BF16/F16 column slice");
static_assert(32 * 18  == 9 * 64,   "Q4_0 column slice");
static_assert(32 * 34  == 17 * 64,  "Q8_0 column slice");
static_assert(32 * 144 == 72 * 64,  "Q4_K column slice");
static_assert(32 * 176 == 88 * 64,  "Q5_K column slice");
static_assert((2 * 210) % 4 == 0,   "Q6_K 2-row pair must be 4B aligned");
static_assert((2 * XDNA_TILE_N_Q6K * 210) % txn::DMA_ADDR_ALIGN == 0,
              "Q6_K 2-col (32-row) coalesced slice must be 64B aligned");

constexpr bool all_column_slices_64b_aligned() {
    for (const TypeInfo & t : k_types) {
        const uint32_t rows_aligned = (t.type == GGML_TYPE_Q6_K) ? (2 * XDNA_TILE_N_Q6K) : XDNA_TILE_N;
        if ((rows_aligned * t.type_size) % txn::DMA_ADDR_ALIGN != 0) {
            return false;
        }
    }
    return true;
}
static_assert(all_column_slices_64b_aligned(), "column slices must be 64B aligned");

const TypeInfo * find_type(ggml_type t) noexcept {
    for (const TypeInfo & ti : k_types) {
        if (ti.type == t) {
            return &ti;
        }
    }
    return nullptr;
}

// ============================================================================
// Shape math (shared by build and loader) with overflow checks
// ============================================================================
struct ShapeInfo {
    const TypeInfo * ti           = nullptr;
    uint32_t         m_tile       = 64;
    uint32_t         m_tiles      = 0;
    uint32_t         n_core       = XDNA_TILE_N;
    uint32_t         n_step       = XDNA_N_STEP;
    uint32_t         n_groups     = 0;
    size_t           row_bytes    = 0;
    size_t           a_bytes      = 0;
    size_t           b_bytes      = 0;
    size_t           c_bytes      = 0;
    size_t           a_tile_bytes = 0;
    size_t           b_col_bytes  = 0;
    size_t           c_tile_bytes = 0;
};

bool mul_ok(size_t x, size_t y, size_t & out) noexcept {
    return !__builtin_mul_overflow(x, y, &out);
}

bool fits_bd_length(size_t bytes) noexcept {
    return bytes % 4 == 0 && bytes / 4 <= std::numeric_limits<uint32_t>::max();
}

std::string fmt_str(const char * fmt, ...) __attribute__((format(printf, 1, 2)));
std::string fmt_str(const char * fmt, ...) {
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return std::string(buf);
}

bool compute_shape(const XdnaKernelShapeKey & key, ShapeInfo & s, std::string & err) {
    s.ti = find_type(key.wtype);
    if (!s.ti) {
        err = fmt_str("weight type %d (%s) is not supported by the NPU kernels",
                      int(key.wtype), ggml_type_name(key.wtype));
        return false;
    }
    if (ggml_blck_size(key.wtype) != s.ti->blck || ggml_type_size(key.wtype) != s.ti->type_size) {
        err = fmt_str("ggml block geometry for %s (blck=%" PRId64 ", size=%zu) differs from the sequencer table",
                      s.ti->stem, ggml_blck_size(key.wtype), ggml_type_size(key.wtype));
        return false;
    }
    if (key.num_cols != 4 && key.num_cols != 8) {
        err = fmt_str("num_cols=%u must be 4 or 8", unsigned(key.num_cols));
        return false;
    }
    if (key.M_padded == 0 || (key.M_padded != 32 && key.M_padded % XDNA_M_STEP != 0)) {
        err = fmt_str("M_padded=%u must be 32 or a positive multiple of %u", key.M_padded, XDNA_M_STEP);
        return false;
    }
    if (key.num_cols == 4 && key.M_padded > 128) {
        err = fmt_str("M_padded=%u exceeds 4-column MemTile SRAM limit (M_macro <= 128 for 2 MiB)", key.M_padded);
        return false;
    }
    if (key.coalesce_2r && key.wtype != GGML_TYPE_Q6_K) {
        err = fmt_str("coalesce_2r is only supported for Q6_K (got %s)", s.ti->stem);
        return false;
    }

    s.n_core = (key.wtype == GGML_TYPE_Q6_K) ? XDNA_TILE_N_Q6K : XDNA_TILE_N;
    s.n_step = s.n_core * uint32_t(key.num_cols);

    if (key.N_padded == 0 || key.N_padded % s.n_step != 0) {
        err = fmt_str("N_padded=%u must be a positive multiple of %u", key.N_padded, s.n_step);
        return false;
    }
    if (key.K == 0 || key.K % uint64_t(s.ti->blck) != 0 || key.K % s.ti->k_align != 0) {
        err = fmt_str("K=%u must be a positive multiple of the %s block size %" PRId64 " and of %u",
                      key.K, s.ti->stem, s.ti->blck, s.ti->k_align);
        return false;
    }
    if (key.wtype == GGML_TYPE_Q6_K) {
        const uint32_t kblocks = key.K / uint32_t(s.ti->blck);
        if ((kblocks % 2 != 0) && !key.coalesce_2r) {
            err = fmt_str("Q6_K with odd K/256 (%u/256=%u) requires coalesce_2r=true", key.K, kblocks);
            return false;
        }
    }

    s.m_tile   = key.M_padded == 32 ? 32u : XDNA_M_STEP;
    s.m_tiles  = key.M_padded / s.m_tile;
    s.n_groups = key.N_padded / s.n_step;

    bool ok = mul_ok(size_t(key.K) / size_t(s.ti->blck), s.ti->type_size, s.row_bytes);
    ok = ok && mul_ok(size_t(key.M_padded) * key.K, sizeof(uint16_t), s.a_bytes);
    ok = ok && mul_ok(s.row_bytes, key.N_padded, s.b_bytes);
    ok = ok && mul_ok(size_t(key.M_padded) * key.N_padded, sizeof(float), s.c_bytes);
    ok = ok && mul_ok(size_t(s.m_tile) * key.K, sizeof(uint16_t), s.a_tile_bytes);
    const size_t b_rows_per_bd = key.coalesce_2r ? (size_t(2) * s.n_core) : size_t(s.n_core);
    ok = ok && mul_ok(s.row_bytes, b_rows_per_bd, s.b_col_bytes);
    s.c_tile_bytes = size_t(s.m_tile) * s.n_core * sizeof(float);
    if (!ok) {
        err = "shape byte size overflows size_t";
        return false;
    }
    if (!fits_bd_length(s.a_tile_bytes) || !fits_bd_length(s.b_col_bytes) || !fits_bd_length(s.c_tile_bytes)) {
        err = fmt_str("per-BD transfer exceeds the 32-bit word length field (A tile %zu B, B slice %zu B)",
                      s.a_tile_bytes, s.b_col_bytes);
        return false;
    }
    return true;
}

// ============================================================================
// R-9 validator core
// ============================================================================
struct BdShadow {
    std::array<uint32_t, txn::SHIM_BD_WORDS> w{};
    bool    touched  = false;
    uint8_t inflight = 0;
};

struct TokenFifo {
    std::array<uint8_t, txn::TASK_QUEUE_DEPTH> bd{};
    uint32_t head  = 0;
    uint32_t count = 0;
};

struct ValidatorState {
    BdShadow             bds[XDNA_ARRAY_COLS][txn::SHIM_NUM_BDS];
    TokenFifo            fifos[XDNA_ARRAY_COLS][2][2]; // [col][dir][chan]
    std::vector<int64_t> locks = std::vector<int64_t>(size_t(XDNA_ARRAY_COLS) * txn::MAX_ROWS * txn::MAX_LOCKS_PER_TILE, 0);
    bool                 saw_merge_sync = false;
};

class Validator {
public:
    Validator(const uint32_t * w, size_t n, XdnaBdValidationResult & r) : w_(w), n_(n), r_(r) {}

    bool run(size_t ea, size_t eb, size_t ec) {
        if (!w_) {
            return fail("null instruction stream pointer");
        }
        if (n_ < txn::HDR_WORDS) {
            return fail(fmt_str("truncated: %zu words < %u-word transaction header", n_, txn::HDR_WORDS));
        }
        const uint32_t h0 = w_[0], h1 = w_[1];
        const uint32_t major = h0 & 0xFF, minor = (h0 >> 8) & 0xFF, devgen = (h0 >> 16) & 0xFF;
        if (major != txn::TXN_MAJOR || minor != txn::TXN_MINOR) {
            return fail(fmt_str("unknown transaction magic/version %u.%u (header word 0x%08x)", major, minor, h0));
        }
        if (devgen < txn::DEV_GEN_MIN || devgen > txn::DEV_GEN_MAX) {
            return fail(fmt_str("unknown transaction magic: device generation %u", devgen));
        }
        const uint32_t num_cols = h1 & 0xFF;
        if (num_cols == 0 || num_cols > XDNA_ARRAY_COLS) {
            return fail(fmt_str("corrupt header: NumCols=%u outside 1..%u (column count)", num_cols, XDNA_ARRAY_COLS));
        }
        num_cols_ = num_cols;
        const uint32_t num_ops  = w_[2];
        const uint32_t txn_size = w_[3];
        if (txn_size % 4 != 0 || txn_size < txn::HDR_WORDS * 4) {
            return fail(fmt_str("corrupt header: TxnSize=%u bytes", txn_size));
        }
        end_ = txn_size / 4;
        if (end_ > n_) {
            return fail(fmt_str("truncated: header declares %zu words but only %zu provided", end_, n_));
        }

        size_t off = txn::HDR_WORDS;
        for (uint32_t i = 0; i < num_ops; ++i) {
            if (off >= end_) {
                return fail(fmt_str("truncated: op %u of %u starts at word %zu beyond stream end %zu", i, num_ops, off, end_));
            }
            size_t pkt = 0;
            if (!parse_op(off, i, pkt)) {
                return false;
            }
            off += pkt;
        }
        if (off != end_) {
            return fail(fmt_str("corrupt stream: %zu trailing words after %u ops", end_ - off, num_ops));
        }

        // R-9 hang gates
        if (r_.lock_acquires != r_.lock_releases) {
            return fail(fmt_str("unbalanced lock acquire/release: %u acquires vs %u releases (deadlock risk)",
                                r_.lock_acquires, r_.lock_releases));
        }
        for (size_t i = 0; i < st_.locks.size(); ++i) {
            if (st_.locks[i] != 0) {
                return fail(fmt_str("unbalanced lock: col %zu row %zu lock %zu left held (deadlock risk)",
                                    i / (txn::MAX_ROWS * txn::MAX_LOCKS_PER_TILE),
                                    (i / txn::MAX_LOCKS_PER_TILE) % txn::MAX_ROWS, i % txn::MAX_LOCKS_PER_TILE));
            }
        }
        if (!st_.saw_merge_sync) {
            for (uint32_t c = 0; c < XDNA_ARRAY_COLS; ++c) {
                for (uint32_t d = 0; d < 2; ++d) {
                    for (uint32_t ch = 0; ch < 2; ++ch) {
                        if (st_.fifos[c][d][ch].count != 0) {
                            return fail(fmt_str("unsynchronized task: col %u %s%u has %u token-issuing tasks never awaited by TCT",
                                                c, d == txn::DIR_MM2S ? "MM2S" : "S2MM", ch, st_.fifos[c][d][ch].count));
                        }
                    }
                }
            }
        }
        if (r_.shim_s2mm_bytes != ec) {
            return fail(fmt_str("S2MM byte total %zu != expected C bytes %zu", r_.shim_s2mm_bytes, ec));
        }
        if (eb > std::numeric_limits<size_t>::max() - ea || r_.shim_mm2s_bytes < ea + eb) {
            return fail(fmt_str("MM2S byte total %zu < expected A + B bytes %zu + %zu", r_.shim_mm2s_bytes, ea, eb));
        }
        if (ea == 0) {
            if (r_.shim_mm2s_bytes != eb) {
                return fail(fmt_str("MM2S byte total %zu != expected B bytes %zu (A empty)", r_.shim_mm2s_bytes, eb));
            }
        } else if ((r_.shim_mm2s_bytes - eb) % ea != 0) {
            return fail(fmt_str("MM2S byte total %zu is not B (%zu) + k * A (%zu)", r_.shim_mm2s_bytes, eb, ea));
        }
        r_.ok = true;
        r_.error_msg.clear();
        return true;
    }

private:
    bool fail(std::string msg) {
        r_.ok        = false;
        r_.error_msg = std::move(msg);
        return false;
    }

    bool need(size_t off, size_t pkt, uint32_t idx, uint32_t op) {
        if (pkt == 0 || pkt > end_ - off) {
            return fail(fmt_str("truncated packet: op %u (opcode %u) needs %zu words at offset %zu, %zu remain",
                                idx, op, pkt, off, end_ - off));
        }
        return true;
    }

    bool check_col(uint64_t col, const char * what) {
        if (col >= num_cols_) {
            return fail(fmt_str("%s targets column index %" PRIu64 " >= %u", what, col, num_cols_));
        }
        return true;
    }

    bool parse_op(size_t off, uint32_t idx, size_t & pkt) {
        const uint32_t hdr = w_[off];
        const uint32_t op  = hdr & 0xFF;
        switch (op) {
        case txn::OP_WRITE: {
            pkt = txn::WRITE_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 5] != txn::WRITE_WORDS * 4) {
                return fail(fmt_str("corrupt WRITE op %u: Size=%u", idx, w_[off + 5]));
            }
            const uint64_t reg = uint64_t(w_[off + 2]) | (uint64_t(w_[off + 3]) << 32);
            return on_reg_write(reg, w_[off + 4], "WRITE");
        }
        case txn::OP_BLOCKWRITE: {
            if (!need(off, txn::BLOCKWRITE_HDR_WORDS, idx, op)) return false;
            const uint32_t size = w_[off + 2];
            if (size % 4 != 0 || size / 4 <= txn::BLOCKWRITE_HDR_WORDS) {
                return fail(fmt_str("corrupt BLOCKWRITE op %u: Size=%u", idx, size));
            }
            pkt = size / 4;
            if (!need(off, pkt, idx, op)) return false;
            const uint64_t reg = w_[off + 1];
            for (size_t i = txn::BLOCKWRITE_HDR_WORDS; i < pkt; ++i) {
                if (!on_reg_write(reg + 4 * (i - txn::BLOCKWRITE_HDR_WORDS), w_[off + i], "BLOCKWRITE")) {
                    return false;
                }
            }
            return true;
        }
        case txn::OP_MASKWRITE:
        case txn::OP_MASKPOLL: {
            pkt = txn::MASK_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 6] != txn::MASK_WORDS * 4) {
                return fail(fmt_str("corrupt MASKWRITE/MASKPOLL op %u: Size=%u", idx, w_[off + 6]));
            }
            const uint64_t reg = uint64_t(w_[off + 2]) | (uint64_t(w_[off + 3]) << 32);
            if (op == txn::OP_MASKPOLL) {
                return check_col(reg >> txn::COL_SHIFT, "MASKPOLL");
            }
            return on_reg_write(reg, w_[off + 4] & w_[off + 5], "MASKWRITE");
        }
        case txn::OP_NOOP:
            pkt = txn::NOOP_WORDS;
            return true;
        default:
            break;
        }

        if (op < txn::OP_CUSTOM_BEGIN) {
            return fail(fmt_str("unknown transaction opcode %u at word %zu (op %u)", op, off, idx));
        }
        if (!need(off, txn::CUSTOM_HDR_WORDS, idx, op)) return false;
        const uint32_t size = w_[off + 1];
        if (size % 4 != 0 || size / 4 < txn::CUSTOM_HDR_WORDS) {
            return fail(fmt_str("corrupt custom op %u (opcode %u): Size=%u", idx, op, size));
        }
        pkt = size / 4;
        if (!need(off, pkt, idx, op)) return false;
        const uint32_t * p  = w_ + off + txn::CUSTOM_HDR_WORDS;
        const size_t     np = pkt - txn::CUSTOM_HDR_WORDS;

        switch (op) {
        case txn::OP_TCT:
            if (np != txn::TCT_PAYLOAD_WORDS) {
                return fail(fmt_str("corrupt TCT op %u: %zu payload words", idx, np));
            }
            return on_tct(p[0], p[1]);
        case txn::OP_DDR_PATCH: {
            if (np != txn::DDR_PATCH_PAYLOAD) {
                return fail(fmt_str("corrupt DDR_PATCH op %u: %zu payload words", idx, np));
            }
            const uint64_t regaddr  = uint64_t(p[0]) | (uint64_t(p[1]) << 32);
            const uint64_t arg_plus = uint64_t(p[4]) | (uint64_t(p[5]) << 32);
            if (!check_col(regaddr >> txn::COL_SHIFT, "DDR_PATCH")) return false;
            if (arg_plus % 4 != 0) {
                return fail(fmt_str("DDR_PATCH op %u: arg_plus 0x%" PRIx64 " is not 4-byte word aligned", idx, arg_plus));
            }
            return true;
        }
        case txn::OP_READ_REGS:
        case txn::OP_RECORD_TIMER:
            return true;
        case txn::OP_MERGE_SYNC:
            st_.saw_merge_sync = true; // opaque multi-token wait: token accounting disabled
            return true;
        case txn::OP_XDNA_LOCK_ACQ:
        case txn::OP_XDNA_LOCK_REL: {
            if (np != txn::LOCK_PAYLOAD_WORDS) {
                return fail(fmt_str("corrupt lock op %u: %zu payload words", idx, np));
            }
            const uint32_t col = (hdr >> 8) & 0xFF, row = (hdr >> 16) & 0xFF, lock = p[0] & 0x3F;
            if (!check_col(col, "lock op")) return false;
            if (row >= txn::MAX_ROWS) {
                return fail(fmt_str("lock op %u: row %u out of range", idx, row));
            }
            int64_t & cnt = st_.locks[(size_t(col) * txn::MAX_ROWS + row) * txn::MAX_LOCKS_PER_TILE + lock];
            if (op == txn::OP_XDNA_LOCK_ACQ) {
                ++cnt;
                ++r_.lock_acquires;
            } else {
                if (cnt <= 0) {
                    return fail(fmt_str("unbalanced lock: release of col %u row %u lock %u without a matching acquire", col, row, lock));
                }
                --cnt;
                ++r_.lock_releases;
            }
            return true;
        }
        default:
            return fail(fmt_str("unknown custom transaction opcode %u at word %zu (op %u)", op, off, idx));
        }
    }

    bool on_reg_write(uint64_t reg_off, uint32_t value, const char * what) {
        const uint64_t col = reg_off >> txn::COL_SHIFT;
        if (!check_col(col, what)) return false;
        const uint32_t row = uint32_t(reg_off >> txn::ROW_SHIFT) & txn::ROW_MASK;
        const uint32_t reg = uint32_t(reg_off) & txn::TILE_REG_MASK;
        if (row != 0) {
            return true; // memtile / core configuration: not ShimDMA
        }
        constexpr uint32_t bd_end = txn::SHIM_BD_BASE + txn::SHIM_NUM_BDS * txn::SHIM_BD_STRIDE;
        if (reg >= txn::SHIM_BD_BASE && reg < bd_end) {
            if (reg % 4 != 0) {
                return fail(fmt_str("%s to ShimDMA BD register 0x%x is not word aligned", what, reg));
            }
            const uint32_t bd = (reg - txn::SHIM_BD_BASE) / txn::SHIM_BD_STRIDE;
            const uint32_t wi = ((reg - txn::SHIM_BD_BASE) % txn::SHIM_BD_STRIDE) / 4;
            BdShadow &     s  = st_.bds[col][bd];
            if (s.inflight != 0) {
                return fail(fmt_str("ShimDMA BD %u on column %u rewritten while its task is still queued", bd, uint32_t(col)));
            }
            s.w[wi]   = value;
            s.touched = true;
            return true;
        }
        switch (reg) {
        case txn::Q_S2MM_0: return on_push(uint32_t(col), txn::DIR_S2MM, 0, value);
        case txn::Q_S2MM_1: return on_push(uint32_t(col), txn::DIR_S2MM, 1, value);
        case txn::Q_MM2S_0: return on_push(uint32_t(col), txn::DIR_MM2S, 0, value);
        case txn::Q_MM2S_1: return on_push(uint32_t(col), txn::DIR_MM2S, 1, value);
        default: return true;
        }
    }

    bool on_push(uint32_t col, uint8_t dir, uint8_t chan, uint32_t value) {
        const uint32_t bd     = value & txn::Q_BD_MASK;
        const uint32_t repeat = (value >> txn::Q_REPEAT_SHIFT) & txn::Q_REPEAT_MASK;
        const bool     token  = (value & txn::Q_TOKEN_BIT) != 0;
        const char *   dname  = dir == txn::DIR_MM2S ? "MM2S" : "S2MM";
        BdShadow &     s      = st_.bds[col][bd];
        if (!s.touched) {
            return fail(fmt_str("%s%u on column %u queues BD %u that was never written", dname, chan, col, bd));
        }
        if ((s.w[7] & txn::BD_VALID_BIT) == 0) {
            return fail(fmt_str("%s%u on column %u queues BD %u without Valid_BD", dname, chan, col, bd));
        }
        const uint64_t len_words = s.w[0];
        if (len_words == 0) {
            return fail(fmt_str("zero-length BD transfer: %s%u column %u BD %u", dname, chan, col, bd));
        }
        const uint64_t addr = uint64_t(s.w[1]) | (uint64_t(s.w[2] & txn::ADDR_HI_MASK) << 32);
        if (addr != 0 && (addr & (txn::DMA_ADDR_ALIGN - 1)) != 0) {
            return fail(fmt_str("ShimDMA host address 0x%" PRIx64 " (%s%u column %u BD %u) is not 64-byte aligned",
                                addr, dname, chan, col, bd));
        }
        const uint64_t bytes = len_words * 4 * (uint64_t(repeat) + 1);
        size_t &       total = dir == txn::DIR_MM2S ? r_.shim_mm2s_bytes : r_.shim_s2mm_bytes;
        if (bytes > std::numeric_limits<size_t>::max() - total) {
            return fail(fmt_str("%s byte total overflows", dname));
        }
        total += size_t(bytes);
        ++r_.bd_count;
        if (token) {
            TokenFifo & f = st_.fifos[col][dir][chan];
            if (f.count >= txn::TASK_QUEUE_DEPTH) {
                return fail(fmt_str("task queue overflow: more than %u outstanding tasks on column %u %s%u",
                                    txn::TASK_QUEUE_DEPTH, col, dname, chan));
            }
            f.bd[(f.head + f.count) % txn::TASK_QUEUE_DEPTH] = uint8_t(bd);
            ++f.count;
            ++s.inflight;
        }
        return true;
    }

    bool on_tct(uint32_t p0, uint32_t p1) {
        const uint32_t dir = p0 & 0xFF, row = (p0 >> 8) & 0xFF, col = (p0 >> 16) & 0xFF;
        const uint32_t col_num = std::max<uint32_t>((p1 >> 8) & 0xFF, 1), chan = (p1 >> 24) & 0xFF;
        if (dir > 1 || chan > 1) {
            return fail(fmt_str("corrupt TCT sync: direction %u channel %u", dir, chan));
        }
        if (!check_col(uint64_t(col) + col_num - 1, "TCT sync")) return false;
        if (row != 0) {
            return true; // non-shim sync: not tracked
        }
        for (uint32_t c = col; c < col + col_num; ++c) {
            TokenFifo & f = st_.fifos[c][dir][chan];
            if (f.count == 0) {
                return fail(fmt_str("TCT sync on column %u %s%u waits for a task that never issued a token (guaranteed hang)",
                                    c, dir == txn::DIR_MM2S ? "MM2S" : "S2MM", chan));
            }
            BdShadow & s = st_.bds[c][f.bd[f.head]];
            if (s.inflight) --s.inflight;
            f.head = (f.head + 1) % txn::TASK_QUEUE_DEPTH;
            --f.count;
        }
        return true;
    }

    const uint32_t *         w_;
    size_t                   n_;
    size_t                   end_      = 0;
    uint32_t                 num_cols_ = XDNA_ARRAY_COLS;
    XdnaBdValidationResult & r_;
    ValidatorState           st_;
};

// ============================================================================
// R-9 validator: mlir-aie v0.1 streams (precompiled IRON bundles)
// ============================================================================
constexpr uint32_t V01_BLOCKWRITE_HDR_WORDS = 4;
constexpr uint32_t V01_TCT_WORDS            = 4;
constexpr uint32_t V01_DDR_PATCH_WORDS      = 12;
constexpr uint32_t V01_NUM_ARGS             = 3;       // A, B, C -> XRT kernel args 3, 4, 5
constexpr uint32_t V01_BD_USE_NEXT_BIT      = 1u << 26;
constexpr uint32_t V01_BD_NEXT_SHIFT        = 27;
constexpr size_t   V01_BO_PAGE              = 4096;    // BO granularity: bound for window over-reads

struct V01Bd {
    std::array<uint32_t, txn::SHIM_BD_WORDS> w{};
    bool     touched  = false;
    bool     patched  = false;
    uint32_t arg      = 0;
    uint64_t arg_plus = 0;
    uint32_t inflight = 0;
};

class ValidatorV01 {
public:
    ValidatorV01(const uint32_t * w, size_t n, XdnaBdValidationResult & r) : w_(w), n_(n), r_(r) {}

    // C must be written exactly once. A and B must be read at least once (IRON designs
    // re-stream them per row block / column strip) and no BD may leave its argument buffer.
    bool run(size_t ea, size_t eb, size_t ec) {
        r_.v01      = true;
        expect_[0]  = ea;
        expect_[1]  = eb;
        expect_[2]  = ec;
        const uint32_t h0 = w_[0], h1 = w_[1];
        const uint32_t devgen = (h0 >> 16) & 0xFF, rows = (h0 >> 24) & 0xFF;
        if (devgen != txn::DEV_GEN_AIE2P) {
            return fail(fmt_str("unknown transaction magic: v0.1 device generation %u (need %u)", devgen,
                                unsigned(txn::DEV_GEN_AIE2P)));
        }
        if (rows != txn::NUM_ROWS) {
            return fail(fmt_str("corrupt header: NumRows=%u (need %u)", rows, unsigned(txn::NUM_ROWS)));
        }
        num_cols_ = h1 & 0xFF;
        if (num_cols_ == 0 || num_cols_ > XDNA_ARRAY_COLS) {
            return fail(fmt_str("corrupt header: NumCols=%u outside 1..%u (column count)", num_cols_, XDNA_ARRAY_COLS));
        }
        const uint32_t num_ops  = w_[2];
        const uint32_t txn_size = w_[3];
        if (txn_size % 4 != 0 || size_t(txn_size / 4) != n_) {
            return fail(fmt_str("%s: header TxnSize=%u bytes but stream holds %zu words",
                                size_t(txn_size / 4) > n_ ? "truncated" : "corrupt header (trailing words)",
                                txn_size, n_));
        }
        size_t off = txn::HDR_WORDS;
        for (uint32_t i = 0; i < num_ops; ++i) {
            if (off >= n_) {
                return fail(fmt_str("truncated: op %u of %u starts at word %zu beyond stream end %zu", i, num_ops, off, n_));
            }
            size_t pkt = 0;
            if (!parse_op(off, i, pkt)) {
                return false;
            }
            off += pkt;
        }
        if (off != n_) {
            return fail(fmt_str("corrupt stream: %zu trailing words after %u ops", n_ - off, num_ops));
        }
        for (uint32_t c = 0; c < XDNA_ARRAY_COLS; ++c) {
            for (uint32_t d = 0; d < 2; ++d) {
                for (uint32_t ch = 0; ch < 2; ++ch) {
                    if (fifos_[c][d][ch].count != 0) {
                        return fail(fmt_str("unsynchronized task: col %u %s%u has %u token-issuing tasks never awaited by TCT",
                                            c, d == txn::DIR_MM2S ? "MM2S" : "S2MM", ch, fifos_[c][d][ch].count));
                    }
                }
            }
        }
        if (r_.shim_s2mm_bytes != ec) {
            return fail(fmt_str("S2MM byte total %zu != expected C bytes %zu", r_.shim_s2mm_bytes, ec));
        }
        if (read_bytes_[0] < ea || read_bytes_[1] < eb) {
            return fail(fmt_str("MM2S byte total too small: A %zu of %zu, B %zu of %zu", read_bytes_[0], ea,
                                read_bytes_[1], eb));
        }
        r_.ok = true;
        r_.error_msg.clear();
        return true;
    }

private:
    bool fail(std::string msg) {
        r_.ok        = false;
        r_.error_msg = std::move(msg);
        return false;
    }

    bool need(size_t off, size_t pkt, uint32_t idx, uint32_t op) {
        if (pkt == 0 || pkt > n_ - off) {
            return fail(fmt_str("truncated packet: op %u (opcode %u) needs %zu words at offset %zu, %zu remain",
                                idx, op, pkt, off, n_ - off));
        }
        return true;
    }

    bool check_col(uint64_t col, const char * what) {
        if (col >= num_cols_) {
            return fail(fmt_str("%s targets column index %" PRIu64 " >= %u", what, col, num_cols_));
        }
        return true;
    }

    bool parse_op(size_t off, uint32_t idx, size_t & pkt) {
        const uint32_t op = w_[off] & 0xFF;
        switch (op) {
        case txn::OP_WRITE: {
            pkt = txn::WRITE_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 5] != txn::WRITE_WORDS * 4) {
                return fail(fmt_str("corrupt WRITE op %u: Size=%u", idx, w_[off + 5]));
            }
            const uint64_t reg = uint64_t(w_[off + 2]) | (uint64_t(w_[off + 3]) << 32);
            return on_reg_write(reg, w_[off + 4], 0xFFFFFFFFu, "WRITE");
        }
        case txn::OP_BLOCKWRITE: {
            if (!need(off, V01_BLOCKWRITE_HDR_WORDS, idx, op)) return false;
            const uint32_t size = w_[off + 3];
            if (size % 4 != 0 || size / 4 <= V01_BLOCKWRITE_HDR_WORDS) {
                return fail(fmt_str("corrupt BLOCKWRITE op %u: Size=%u", idx, size));
            }
            pkt = size / 4;
            if (!need(off, pkt, idx, op)) return false;
            const uint64_t reg = w_[off + 2];
            for (size_t i = V01_BLOCKWRITE_HDR_WORDS; i < pkt; ++i) {
                if (!on_reg_write(reg + 4 * (i - V01_BLOCKWRITE_HDR_WORDS), w_[off + i], 0xFFFFFFFFu, "BLOCKWRITE")) {
                    return false;
                }
            }
            return true;
        }
        case txn::OP_MASKWRITE: {
            pkt = txn::MASK_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 6] != txn::MASK_WORDS * 4) {
                return fail(fmt_str("corrupt MASKWRITE op %u: Size=%u", idx, w_[off + 6]));
            }
            const uint64_t reg = uint64_t(w_[off + 2]) | (uint64_t(w_[off + 3]) << 32);
            return on_reg_write(reg, w_[off + 4], w_[off + 5], "MASKWRITE");
        }
        case txn::OP_MASKPOLL: {
            pkt = txn::MASK_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 6] != txn::MASK_WORDS * 4) {
                return fail(fmt_str("corrupt MASKPOLL op %u: Size=%u", idx, w_[off + 6]));
            }
            const uint64_t reg = uint64_t(w_[off + 2]) | (uint64_t(w_[off + 3]) << 32);
            // A poll is a read: it must not register a write on the target register.
            if (!check_col(reg >> txn::COL_SHIFT, "MASKPOLL")) return false;
            // A poll that can never succeed stalls the transaction until the host
            // dispatch timeout forces fault recovery. Allow only ShimDMA channel status
            // registers (hardware-updated) and satisfiable conditions.
            const uint32_t row      = uint32_t(reg >> txn::ROW_SHIFT) & txn::ROW_MASK;
            const uint32_t tile_reg = uint32_t(reg) & txn::TILE_REG_MASK;
            if (row != 0 || tile_reg < txn::SHIM_DMA_STATUS_FIRST || tile_reg > txn::SHIM_DMA_STATUS_LAST ||
                (tile_reg - txn::SHIM_DMA_STATUS_FIRST) % 4 != 0) {
                return fail(fmt_str("MASKPOLL op %u: row %u register 0x%x is not a ShimDMA channel status register",
                                    idx, row, tile_reg));
            }
            if ((w_[off + 4] & ~w_[off + 5]) != 0) {
                return fail(fmt_str("MASKPOLL op %u: value 0x%08x has bits outside mask 0x%08x and can never match",
                                    idx, w_[off + 4], w_[off + 5]));
            }
            // Well-formed, but the amdxdna 0.10.0 driver rejects it at submission
            // ("Unsupported op 4", measured 2026-12-12 on the 27b q6k bundles), which
            // forces R-9 fault recovery. Reject here so the bundle falls back to CPU
            // cleanly; the bundle must be regenerated without task-queue polls.
            return fail(fmt_str("MASKPOLL op %u (opcode 4) is not supported by the amdxdna driver; "
                                "regenerate this bundle without task-queue polls", idx));
        }
        case txn::OP_TCT: {
            pkt = V01_TCT_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 1] != V01_TCT_WORDS * 4) {
                return fail(fmt_str("corrupt TCT op %u: Size=%u", idx, w_[off + 1]));
            }
            return on_tct(w_[off + 2], w_[off + 3]);
        }
        case txn::OP_DDR_PATCH: {
            pkt = V01_DDR_PATCH_WORDS;
            if (!need(off, pkt, idx, op)) return false;
            if (w_[off + 1] != V01_DDR_PATCH_WORDS * 4) {
                return fail(fmt_str("corrupt DDR_PATCH op %u: Size=%u", idx, w_[off + 1]));
            }
            const uint64_t regaddr  = uint64_t(w_[off + 6]) | (uint64_t(w_[off + 7]) << 32);
            const uint64_t arg      = uint64_t(w_[off + 8]) | (uint64_t(w_[off + 9]) << 32);
            const uint64_t arg_plus = uint64_t(w_[off + 10]) | (uint64_t(w_[off + 11]) << 32);
            return on_patch(idx, regaddr, arg, arg_plus);
        }
        default:
            return fail(fmt_str("unknown transaction opcode %u at word %zu (op %u)", op, off, idx));
        }
    }

    bool on_patch(uint32_t idx, uint64_t regaddr, uint64_t arg, uint64_t arg_plus) {
        const uint64_t col = regaddr >> txn::COL_SHIFT;
        if (!check_col(col, "DDR_PATCH")) return false;
        const uint32_t row = uint32_t(regaddr >> txn::ROW_SHIFT) & txn::ROW_MASK;
        const uint32_t reg = uint32_t(regaddr) & txn::TILE_REG_MASK;
        constexpr uint32_t bd_end = txn::SHIM_BD_BASE + txn::SHIM_NUM_BDS * txn::SHIM_BD_STRIDE;
        if (row != 0 || reg < txn::SHIM_BD_BASE || reg >= bd_end ||
            (reg - txn::SHIM_BD_BASE) % txn::SHIM_BD_STRIDE != 4) {
            return fail(fmt_str("DDR_PATCH op %u: register 0x%" PRIx64 " is not a ShimDMA BD address word", idx, regaddr));
        }
        V01Bd & bd = bds_[col][(reg - txn::SHIM_BD_BASE) / txn::SHIM_BD_STRIDE];
        if (!bd.touched) {
            return fail(fmt_str("DDR_PATCH op %u patches a BD that was never written", idx));
        }
        if (bd.inflight != 0) {
            return fail(fmt_str("DDR_PATCH op %u rewrites a BD while its task is still queued", idx));
        }
        if (arg >= V01_NUM_ARGS) {
            return fail(fmt_str("DDR_PATCH op %u: argument index %" PRIu64 " out of range", idx, arg));
        }
        // ShimDMA addresses are word aligned; native Q6_K windows start on 32B boundaries.
        if (arg_plus % 4 != 0) {
            return fail(fmt_str("DDR_PATCH op %u: arg_plus 0x%" PRIx64 " is not 4-byte word aligned", idx, arg_plus));
        }
        bd.patched  = true;
        bd.arg      = uint32_t(arg);
        bd.arg_plus = arg_plus;
        return true;
    }

    bool on_reg_write(uint64_t reg_off, uint32_t value, uint32_t mask, const char * what) {
        const uint64_t col = reg_off >> txn::COL_SHIFT;
        if (!check_col(col, what)) return false;
        const uint32_t row = uint32_t(reg_off >> txn::ROW_SHIFT) & txn::ROW_MASK;
        const uint32_t reg = uint32_t(reg_off) & txn::TILE_REG_MASK;
        if (row != 0) {
            return true;
        }
        constexpr uint32_t bd_end = txn::SHIM_BD_BASE + txn::SHIM_NUM_BDS * txn::SHIM_BD_STRIDE;
        if (reg >= txn::SHIM_BD_BASE && reg < bd_end) {
            if (reg % 4 != 0) {
                return fail(fmt_str("%s to ShimDMA BD register 0x%x is not word aligned", what, reg));
            }
            const uint32_t bd = (reg - txn::SHIM_BD_BASE) / txn::SHIM_BD_STRIDE;
            const uint32_t wi = ((reg - txn::SHIM_BD_BASE) % txn::SHIM_BD_STRIDE) / 4;
            V01Bd &        s  = bds_[col][bd];
            if (s.inflight != 0) {
                return fail(fmt_str("ShimDMA BD %u on column %u rewritten while its task is still queued", bd, uint32_t(col)));
            }
            s.w[wi]   = (s.w[wi] & ~mask) | (value & mask);
            s.touched = true;
            if (wi == 1) {
                s.patched = false; // a raw address write discards the host-buffer binding
            }
            return true;
        }
        const bool queue = reg == txn::Q_S2MM_0 || reg == txn::Q_S2MM_1 || reg == txn::Q_MM2S_0 || reg == txn::Q_MM2S_1;
        if (!queue) {
            return true;
        }
        if (mask != 0xFFFFFFFFu) {
            return fail(fmt_str("%s to a task queue register must be a full word write", what));
        }
        const uint8_t dir  = (reg == txn::Q_MM2S_0 || reg == txn::Q_MM2S_1) ? txn::DIR_MM2S : txn::DIR_S2MM;
        const uint8_t chan = (reg == txn::Q_S2MM_1 || reg == txn::Q_MM2S_1) ? 1 : 0;
        return on_push(uint32_t(col), dir, chan, value);
    }

    bool on_push(uint32_t col, uint8_t dir, uint8_t chan, uint32_t value) {
        const uint32_t first  = value & txn::Q_BD_MASK;
        const uint32_t repeat = (value >> txn::Q_REPEAT_SHIFT) & txn::Q_REPEAT_MASK;
        const bool     token  = (value & txn::Q_TOKEN_BIT) != 0;
        const char *   dname  = dir == txn::DIR_MM2S ? "MM2S" : "S2MM";
        uint32_t       bd     = first;
        uint32_t       seen   = 0;
        std::array<uint32_t, txn::SHIM_NUM_BDS> chain{};
        uint32_t       n_chain = 0;
        for (;;) {
            if (seen & (1u << bd)) {
                return fail(fmt_str("%s%u on column %u: BD chain starting at %u loops (never completes)", dname, chan, col, first));
            }
            seen |= 1u << bd;
            V01Bd & s = bds_[col][bd];
            if (!s.touched) {
                return fail(fmt_str("%s%u on column %u queues BD %u that was never written", dname, chan, col, bd));
            }
            if ((s.w[7] & txn::BD_VALID_BIT) == 0) {
                return fail(fmt_str("%s%u on column %u queues BD %u without Valid_BD", dname, chan, col, bd));
            }
            if (s.w[0] == 0) {
                return fail(fmt_str("zero-length BD transfer: %s%u column %u BD %u", dname, chan, col, bd));
            }
            if (!s.patched) {
                return fail(fmt_str("%s%u on column %u queues BD %u without a host address patch", dname, chan, col, bd));
            }
            const uint64_t len   = uint64_t(s.w[0]) * 4;
            // Device writes are bounded by the C size whichever argument receives them.
            const size_t   size  = dir == txn::DIR_S2MM ? expect_[2] : expect_[s.arg];
            const uint64_t limit = (uint64_t(size) + V01_BO_PAGE - 1) / V01_BO_PAGE * V01_BO_PAGE;
            if (s.arg_plus > limit || len > limit - s.arg_plus) {
                return fail(fmt_str("%s%u column %u BD %u leaves argument %u: offset %" PRIu64 " + %" PRIu64 " > %zu bytes",
                                    dname, chan, col, bd, s.arg, s.arg_plus, len, size));
            }
            const uint64_t bytes = len * (uint64_t(repeat) + 1);
            size_t &       total = dir == txn::DIR_MM2S ? r_.shim_mm2s_bytes : r_.shim_s2mm_bytes;
            total += size_t(bytes);
            if (dir == txn::DIR_MM2S) {
                read_bytes_[s.arg] += size_t(bytes);
                r_.mm2s_arg_mask |= uint8_t(1u << s.arg);
            } else {
                r_.s2mm_arg_mask |= uint8_t(1u << s.arg);
            }
            r_.arg_extent[s.arg] = std::max(r_.arg_extent[s.arg], size_t(s.arg_plus + len));
            ++r_.bd_count;
            chain[n_chain++] = bd;
            if ((s.w[7] & V01_BD_USE_NEXT_BIT) == 0) {
                break;
            }
            bd = (s.w[7] >> V01_BD_NEXT_SHIFT) & txn::Q_BD_MASK;
        }
        if (token) {
            V01Fifo & f = fifos_[col][dir][chan];
            if (f.count >= txn::TASK_QUEUE_DEPTH) {
                return fail(fmt_str("task queue overflow: more than %u outstanding tasks on column %u %s%u",
                                    txn::TASK_QUEUE_DEPTH, col, dname, chan));
            }
            const uint32_t slot = (f.head + f.count) % txn::TASK_QUEUE_DEPTH;
            f.mask[slot] = seen;
            ++f.count;
            for (uint32_t i = 0; i < n_chain; ++i) {
                ++bds_[col][chain[i]].inflight;
            }
        }
        return true;
    }

    bool on_tct(uint32_t p0, uint32_t p1) {
        const uint32_t dir = p0 & 0xFF, row = (p0 >> 8) & 0xFF, col = (p0 >> 16) & 0xFF;
        const uint32_t col_num = std::max<uint32_t>((p1 >> 16) & 0xFF, 1), chan = (p1 >> 24) & 0xFF;
        if (dir > 1 || chan > 1) {
            return fail(fmt_str("corrupt TCT sync: direction %u channel %u", dir, chan));
        }
        if (!check_col(uint64_t(col) + col_num - 1, "TCT sync")) return false;
        if (row != 0) {
            return true;
        }
        for (uint32_t c = col; c < col + col_num; ++c) {
            V01Fifo & f = fifos_[c][dir][chan];
            if (f.count == 0) {
                return fail(fmt_str("TCT sync on column %u %s%u waits for a task that never issued a token (guaranteed hang)",
                                    c, dir == txn::DIR_MM2S ? "MM2S" : "S2MM", chan));
            }
            for (uint32_t b = 0; b < txn::SHIM_NUM_BDS; ++b) {
                if ((f.mask[f.head] & (1u << b)) && bds_[c][b].inflight) {
                    --bds_[c][b].inflight;
                }
            }
            f.head = (f.head + 1) % txn::TASK_QUEUE_DEPTH;
            --f.count;
        }
        return true;
    }

    struct V01Fifo {
        std::array<uint32_t, txn::TASK_QUEUE_DEPTH> mask{}; // BD set of each outstanding task
        uint32_t head  = 0;
        uint32_t count = 0;
    };

    const uint32_t *         w_;
    size_t                   n_;
    uint32_t                 num_cols_ = XDNA_ARRAY_COLS;
    XdnaBdValidationResult & r_;
    size_t                   expect_[V01_NUM_ARGS]     = {};
    size_t                   read_bytes_[V01_NUM_ARGS] = {};
    V01Bd                    bds_[XDNA_ARRAY_COLS][txn::SHIM_NUM_BDS];
    V01Fifo                  fifos_[XDNA_ARRAY_COLS][2][2];
};

// ============================================================================
// T2 transaction builder
// ============================================================================
class TxnBuilder {
public:
    TxnBuilder() { w_.assign(txn::HDR_WORDS, 0); }

    // Returns the index of the first payload word.
    size_t blockwrite(uint32_t col, uint32_t row, uint32_t reg, const uint32_t * data, uint32_t n) {
        w_.push_back(hdr(txn::OP_BLOCKWRITE, col, row));
        w_.push_back(uint32_t(txn::reg_off(col, row, reg)));
        w_.push_back((txn::BLOCKWRITE_HDR_WORDS + n) * 4);
        const size_t first = w_.size();
        w_.insert(w_.end(), data, data + n);
        ++ops_;
        return first;
    }

    void write32(uint32_t col, uint32_t row, uint32_t reg, uint32_t value) {
        const uint64_t ro = txn::reg_off(col, row, reg);
        w_.insert(w_.end(), { hdr(txn::OP_WRITE, col, row), 0u, uint32_t(ro), uint32_t(ro >> 32), value,
                              txn::WRITE_WORDS * 4 });
        ++ops_;
    }

    void custom(uint8_t op, uint32_t col, uint32_t row, std::initializer_list<uint32_t> payload) {
        w_.push_back(hdr(op, col, row));
        w_.push_back(uint32_t((txn::CUSTOM_HDR_WORDS + payload.size()) * 4));
        w_.insert(w_.end(), payload);
        ++ops_;
    }

    bool finalize(std::vector<uint32_t> & out, uint8_t num_cols = XDNA_ARRAY_COLS) {
        if (w_.size() > std::numeric_limits<uint32_t>::max() / 4) {
            return false;
        }
        w_[0] = txn::TXN_MAJOR | (uint32_t(txn::TXN_MINOR) << 8) | (uint32_t(txn::DEV_GEN_AIE2P) << 16) |
                (uint32_t(txn::NUM_ROWS) << 24);
        w_[1] = uint32_t(num_cols) | (uint32_t(txn::NUM_MEMTILE_ROWS) << 8);
        w_[2] = ops_;
        w_[3] = uint32_t(w_.size() * 4);
        out   = std::move(w_);
        return true;
    }

private:
    static uint32_t hdr(uint8_t op, uint32_t col, uint32_t row) { return op | (col << 8) | (row << 16); }

    std::vector<uint32_t> w_;
    uint32_t              ops_ = 0;
};

enum ChanKind : uint32_t { CH_A = 0, CH_B = 1, CH_C = 2, CH_COUNT = 3 };

struct ChanSpec {
    uint8_t  dir;
    uint8_t  chan;
    uint32_t queue_reg;
    uint8_t  lock_id;
    uint8_t  bd_base;
    uint8_t  arg;
};

constexpr ChanSpec k_chans[CH_COUNT] = {
    { txn::DIR_MM2S, 0, txn::Q_MM2S_0, 0, 0, 0 }, // A: bf16 activations
    { txn::DIR_MM2S, 1, txn::Q_MM2S_1, 1, 4, 1 }, // B: native GGUF weights
    { txn::DIR_S2MM, 0, txn::Q_S2MM_0, 2, 8, 2 }, // C: fp32 output
};
static_assert(8 + txn::TASK_QUEUE_DEPTH <= txn::SHIM_NUM_BDS, "BD groups must fit in 16 shim BDs");

class T2Generator {
public:
    T2Generator(const XdnaKernelShapeKey & key, const ShapeInfo & s) : key_(key), s_(s) {}

    bool generate(std::vector<uint32_t> & words, std::vector<XdnaInstPatchPoint> & patches, std::string & err) {
        const size_t   K        = key_.K;
        const size_t   N        = key_.N_padded;
        const uint32_t ncols    = key_.num_cols;
        const uint32_t kblocks  = uint32_t(K / size_t(s_.ti->blck));
        const uint32_t b_words  = uint32_t(s_.b_col_bytes / 4);
        const uint32_t a_words  = uint32_t(s_.a_tile_bytes / 4);
        const uint32_t c_words  = uint32_t(s_.c_tile_bytes / 4);

        for (uint32_t g = 0; g < s_.n_groups; ++g) {
            const size_t n0 = size_t(g) * s_.n_step;
            if (key_.coalesce_2r) {
                // Q6_K 2-row coalesced ShimDMA: pair_bytes = 2 * (K/256) * 210 (always 0 mod 4).
                // Each even column (0, 2, ...) streams 16 row-pairs = 32 rows (64B-aligned offset).
                const uint32_t pair_words = uint32_t((2 * s_.row_bytes) / 4);
                const uint32_t n_pairs    = s_.n_core;
                for (uint32_t c = 0; c < ncols; c += 2) {
                    const uint64_t addend = uint64_t(n0 + size_t(s_.n_core) * c) * s_.row_bytes;
                    if (!submit(c, CH_B, b_words, addend, pair_words, n_pairs, pair_words, kblocks, err)) {
                        return false;
                    }
                }
            } else {
                for (uint32_t c = 0; c < ncols; ++c) {
                    const uint64_t addend = uint64_t(n0 + size_t(s_.n_core) * c) * s_.row_bytes;
                    if (!submit(c, CH_B, b_words, addend, b_words, 1, 0, kblocks, err)) return false;
                }
            }
            for (uint32_t t = 0; t < s_.m_tiles; ++t) {
                const size_t m0 = size_t(t) * s_.m_tile;
                const uint64_t a_add = uint64_t(m0) * K * sizeof(uint16_t);
                if (!submit(t % ncols, CH_A, a_words, a_add, uint32_t(K / 2), s_.m_tile,
                            uint32_t(K / 2), uint32_t(K / XDNA_TILE_K), err)) {
                    return false;
                }
                for (uint32_t c = 0; c < ncols; ++c) {
                    const uint64_t c_add = (uint64_t(m0) * N + n0 + uint64_t(s_.n_core) * c) * sizeof(float);
                    if (!submit(c, CH_C, c_words, c_add, s_.n_core, s_.m_tile, uint32_t(N), 1, err)) return false;
                }
            }
        }
        for (uint32_t c = 0; c < ncols; ++c) {
            for (uint32_t k = 0; k < CH_COUNT; ++k) {
                while (issued_[c][k] > retired_[c][k]) {
                    retire(c, k);
                }
            }
        }
        if (!b_.finalize(words, key_.num_cols)) {
            err = "transaction stream exceeds 4 GiB TxnSize";
            return false;
        }
        patches = std::move(patches_);
        return true;
    }

private:
    bool submit(uint32_t col, uint32_t kind, uint32_t len_words, uint64_t addend, uint32_t d0, uint32_t d1,
                uint32_t d1_stride, uint32_t iters, std::string & err) {
        if (addend % txn::DMA_ADDR_ALIGN != 0) {
            err = fmt_str("internal: byte_addend 0x%" PRIx64 " (arg %u) is not 64-byte aligned", addend, k_chans[kind].arg);
            return false;
        }
        const ChanSpec & cs = k_chans[kind];
        if (issued_[col][kind] - retired_[col][kind] >= txn::TASK_QUEUE_DEPTH) {
            retire(col, kind);
        }
        const uint32_t bd = cs.bd_base + uint32_t(issued_[col][kind] % txn::TASK_QUEUE_DEPTH);

        b_.custom(txn::OP_XDNA_LOCK_ACQ, col, 0, { uint32_t(cs.lock_id) | (1u << 8) });
        const uint32_t payload[txn::SHIM_BD_WORDS] = {
            len_words,
            uint32_t(addend & 0xFFFFFFFFull),
            uint32_t((addend >> 32) & txn::ADDR_HI_MASK),
            d0,
            d1,
            d1_stride,
            iters,
            txn::BD_VALID_BIT,
        };
        const size_t first = b_.blockwrite(col, 0, txn::SHIM_BD_BASE + bd * txn::SHIM_BD_STRIDE, payload, txn::SHIM_BD_WORDS);
        XdnaInstPatchPoint pp;
        pp.word_offset_lo = uint32_t(first + 1);
        pp.word_offset_hi = uint32_t(first + 2);
        pp.arg_index      = cs.arg;
        pp.byte_addend    = addend;
        patches_.push_back(pp);
        b_.write32(col, 0, cs.queue_reg, bd | txn::Q_TOKEN_BIT);
        ++issued_[col][kind];
        return true;
    }

    void retire(uint32_t col, uint32_t kind) {
        const ChanSpec & cs = k_chans[kind];
        b_.custom(txn::OP_TCT, col, 0, { uint32_t(cs.dir) | (0u << 8) | (col << 16), 1u | (1u << 8) | (uint32_t(cs.chan) << 24) });
        b_.custom(txn::OP_XDNA_LOCK_REL, col, 0, { uint32_t(cs.lock_id) | (1u << 8) });
        ++retired_[col][kind];
    }

    const XdnaKernelShapeKey &      key_;
    const ShapeInfo &               s_;
    TxnBuilder                      b_;
    std::vector<XdnaInstPatchPoint> patches_;
    uint64_t                        issued_[XDNA_ARRAY_COLS][CH_COUNT]  = {};
    uint64_t                        retired_[XDNA_ARRAY_COLS][CH_COUNT] = {};
};

// ============================================================================
// T1 disk cache (.bin + .seqmeta)
// ============================================================================
constexpr const char * k_meta_magic   = "xdna-seqmeta";
constexpr int          k_meta_version = 1;
// Generator tags accepted on load. Bump the T2 tag whenever the provisional encoding
// changes (e.g. after G-SEQ) so stale caches that still parse are regenerated.
constexpr const char * k_gen_t2       = "t2v1";
constexpr const char * k_gen_iron     = "iron";
constexpr uintmax_t    k_max_bin_bytes = 256ull * 1024 * 1024;

std::string artifact_stem(const TypeInfo & ti, const XdnaKernelShapeKey & key) {
    std::string stem = fmt_str("xgemm_%s_m%u_n%u_k%u", ti.stem, key.M_padded, key.N_padded, key.K);
    if (key.num_cols != 8) {
        stem += fmt_str("_c%u", unsigned(key.num_cols));
    }
    if (key.coalesce_2r) {
        stem += "_2r";
    }
    if (key.accumulate_c) {
        stem += "_acc";
    }
    return stem;
}

bool read_bin(const fs::path & p, size_t expect_words, std::vector<uint32_t> & out, std::string & why) {
    std::error_code ec;
    const uintmax_t sz = fs::file_size(p, ec);
    if (ec) {
        why = "cannot stat .bin";
        return false;
    }
    if (sz % 4 != 0 || sz > k_max_bin_bytes || sz != uintmax_t(expect_words) * 4) {
        why = fmt_str(".bin size %ju does not match n_words %zu", sz, expect_words);
        return false;
    }
    std::ifstream f(p, std::ios::binary);
    if (!f) {
        why = "cannot open .bin";
        return false;
    }
    out.resize(expect_words);
    f.read(reinterpret_cast<char *>(out.data()), std::streamsize(sz));
    if (!f || f.gcount() != std::streamsize(sz)) {
        why = "short read on .bin";
        return false;
    }
    return true;
}

struct SeqMeta {
    std::string                     stem;
    std::string                     generator;
    uint64_t                        M = 0, N = 0, K = 0, n_words = 0;
    uint64_t                        ea = 0, eb = 0, ec = 0;
    uint8_t                         num_cols     = 8;
    bool                            coalesce_2r  = false;
    bool                            accumulate_c = false;
    std::vector<XdnaInstPatchPoint> patches;
};

bool parse_meta(const fs::path & p, SeqMeta & m, std::string & why) {
    std::ifstream f(p);
    if (!f) {
        why = "cannot open .seqmeta";
        return false;
    }
    std::string magic;
    int         version = 0;
    if (!(f >> magic >> version) || magic != k_meta_magic || version != k_meta_version) {
        why = "bad .seqmeta magic/version";
        return false;
    }
    uint64_t n_patches = 0;
    bool     have_end  = false;
    uint32_t seen      = 0;
    std::string tok;
    while (f >> tok) {
        if (tok == "end") {
            have_end = true;
            break;
        } else if (tok == "generator") {
            if (!(f >> m.generator)) break;
            seen |= 512;
        } else if (tok == "stem") {
            if (!(f >> m.stem)) break;
            seen |= 1;
        } else if (tok == "M_padded") {
            if (!(f >> m.M)) break;
            seen |= 2;
        } else if (tok == "N_padded") {
            if (!(f >> m.N)) break;
            seen |= 4;
        } else if (tok == "K") {
            if (!(f >> m.K)) break;
            seen |= 8;
        } else if (tok == "n_words") {
            if (!(f >> m.n_words)) break;
            seen |= 16;
        } else if (tok == "expected_a") {
            if (!(f >> m.ea)) break;
            seen |= 32;
        } else if (tok == "expected_b") {
            if (!(f >> m.eb)) break;
            seen |= 64;
        } else if (tok == "expected_c") {
            if (!(f >> m.ec)) break;
            seen |= 128;
        } else if (tok == "num_cols") {
            uint64_t v = 0;
            if (!(f >> v) || (v != 4 && v != 8)) {
                why = "num_cols out of range in .seqmeta";
                return false;
            }
            m.num_cols = uint8_t(v);
        } else if (tok == "coalesce_2r") {
            uint64_t v = 0;
            if (!(f >> v) || v > 1) {
                why = "coalesce_2r out of range in .seqmeta";
                return false;
            }
            m.coalesce_2r = (v != 0);
        } else if (tok == "accumulate_c") {
            uint64_t v = 0;
            if (!(f >> v) || v > 1) {
                why = "accumulate_c out of range in .seqmeta";
                return false;
            }
            m.accumulate_c = (v != 0);
        } else if (tok == "n_patches") {
            if (!(f >> n_patches)) break;
            if (n_patches > (1u << 24)) {
                why = "n_patches out of range";
                return false;
            }
            m.patches.reserve(size_t(n_patches));
            seen |= 256;
        } else if (tok == "patch") {
            uint64_t lo = 0, hi = 0, arg = 0, add = 0;
            if (!(f >> lo >> hi >> arg >> add)) break;
            if (lo > std::numeric_limits<uint32_t>::max() || hi > std::numeric_limits<uint32_t>::max() || arg > 2) {
                why = "patch field out of range";
                return false;
            }
            XdnaInstPatchPoint pp;
            pp.word_offset_lo = uint32_t(lo);
            pp.word_offset_hi = uint32_t(hi);
            pp.arg_index      = uint8_t(arg);
            pp.byte_addend    = add;
            m.patches.push_back(pp);
        } else {
            why = "unknown .seqmeta key '" + tok + "'";
            return false;
        }
    }
    if (!have_end || seen != 1023u || m.patches.size() != n_patches) {
        why = "incomplete .seqmeta";
        return false;
    }
    return true;
}

bool try_load_artifact(const fs::path & dir, const TypeInfo & ti, const XdnaKernelShapeKey & key, const ShapeInfo & s,
                       XdnaInstSequence & out, std::string & why) {
    const std::string base = artifact_stem(ti, key);
    const fs::path    bin  = dir / (base + ".bin");
    const fs::path    meta = dir / (base + ".seqmeta");
    std::error_code   ec;
    if (!fs::is_regular_file(bin, ec) || !fs::is_regular_file(meta, ec)) {
        why.clear(); // simply absent
        return false;
    }
    SeqMeta m;
    if (!parse_meta(meta, m, why)) {
        return false;
    }
    if (m.generator != k_gen_t2 && m.generator != k_gen_iron) {
        why = "unsupported .seqmeta generator '" + m.generator + "'";
        return false;
    }
    if (m.stem != ti.stem || m.M != key.M_padded || m.N != key.N_padded || m.K != key.K ||
        m.num_cols != key.num_cols || m.coalesce_2r != key.coalesce_2r || m.accumulate_c != key.accumulate_c) {
        why = "shape key mismatch in .seqmeta";
        return false;
    }
    if (m.ea != s.a_bytes || m.eb != s.b_bytes || m.ec != s.c_bytes) {
        why = "expected byte sizes in .seqmeta disagree with the shape";
        return false;
    }
    if (m.n_words < txn::HDR_WORDS || m.n_words > k_max_bin_bytes / 4) {
        why = "n_words out of range";
        return false;
    }
    std::vector<uint32_t> words;
    if (!read_bin(bin, size_t(m.n_words), words, why)) {
        return false;
    }
    for (const XdnaInstPatchPoint & p : m.patches) {
        if (p.word_offset_lo >= words.size() || p.word_offset_hi >= words.size() || p.word_offset_lo == p.word_offset_hi) {
            why = "patch word offset out of range";
            return false;
        }
        if (p.byte_addend % txn::DMA_ADDR_ALIGN != 0) {
            why = fmt_str("patch byte_addend 0x%" PRIx64 " is not 64-byte aligned", p.byte_addend);
            return false;
        }
    }
    const XdnaBdValidationResult vr = xdna_validate_inst_stream(words.data(), words.size(), s.a_bytes, s.b_bytes, s.c_bytes);
    if (!vr.ok) {
        why = "static BD check failed: " + vr.error_msg;
        return false;
    }
    // The patch points must also be safe once applied: patch a copy with distinct 48-bit
    // 64B-aligned bases and re-check (catches patch points aimed at length/opcode words).
    std::vector<uint32_t> probe = words;
    xdna_patch_sequence_addresses(probe, m.patches, 0x00007F0000000000ull, 0x00007E0000000000ull, 0x00007D0000000000ull);
    const XdnaBdValidationResult vp = xdna_validate_inst_stream(probe.data(), probe.size(), s.a_bytes, s.b_bytes, s.c_bytes);
    if (!vp.ok) {
        why = "static BD check failed after applying patch points: " + vp.error_msg;
        return false;
    }
    out.words   = std::move(words);
    out.patches = std::move(m.patches);
    return true;
}

bool write_file_atomic(const fs::path & p, const void * data, size_t n) {
    static std::atomic<uint64_t> counter{0};
    const fs::path tmp = p.string() + fmt_str(".tmp.%ld.%" PRIu64, long(::getpid()), counter.fetch_add(1));
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            return false;
        }
        f.write(static_cast<const char *>(data), std::streamsize(n));
        f.flush();
        if (!f) {
            f.close();
            std::error_code ec;
            fs::remove(tmp, ec);
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, p, ec);
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

void persist_artifact(const std::string & cache_dir, const TypeInfo & ti, const XdnaKernelShapeKey & key,
                      const XdnaInstSequence & seq) {
    if (cache_dir.empty()) {
        return;
    }
    std::error_code ec;
    const fs::path  dir(cache_dir);
    fs::create_directories(dir, ec);
    if (ec && !fs::is_directory(dir)) {
        XDNA_LOG(LogLevel::DEBUG, "seq: cache dir %s not writable (%s)", cache_dir.c_str(), ec.message().c_str());
        return;
    }
    const std::string base = artifact_stem(ti, key);

    std::ostringstream m;
    m << k_meta_magic << ' ' << k_meta_version << '\n'
      << "generator " << k_gen_t2 << '\n'
      << "stem " << ti.stem << '\n'
      << "M_padded " << key.M_padded << '\n'
      << "N_padded " << key.N_padded << '\n'
      << "K " << key.K << '\n'
      << "num_cols " << unsigned(key.num_cols) << '\n'
      << "coalesce_2r " << (key.coalesce_2r ? 1 : 0) << '\n'
      << "accumulate_c " << (key.accumulate_c ? 1 : 0) << '\n'
      << "n_words " << seq.words.size() << '\n'
      << "expected_a " << seq.expected_a_bytes << '\n'
      << "expected_b " << seq.expected_b_bytes << '\n'
      << "expected_c " << seq.expected_c_bytes << '\n'
      << "n_patches " << seq.patches.size() << '\n';
    for (const XdnaInstPatchPoint & p : seq.patches) {
        m << "patch " << p.word_offset_lo << ' ' << p.word_offset_hi << ' ' << unsigned(p.arg_index) << ' '
          << p.byte_addend << '\n';
    }
    m << "end\n";
    const std::string meta = m.str();

    // .bin first, .seqmeta last: a reader that sees a stale/mismatched pair rejects it
    // (n_words vs file size + full static re-validation) and regenerates.
    const bool ok = write_file_atomic(dir / (base + ".bin"), seq.words.data(), seq.words.size() * sizeof(uint32_t)) &&
                    write_file_atomic(dir / (base + ".seqmeta"), meta.data(), meta.size());
    if (!ok) {
        XDNA_LOG(LogLevel::DEBUG, "seq: failed to persist %s to %s (non-fatal)", base.c_str(), cache_dir.c_str());
    }
}

} // namespace

// ============================================================================
// Public API
// ============================================================================
bool xdna_dtype_supported_by_npu(ggml_type wtype) noexcept {
    return find_type(wtype) != nullptr;
}

XdnaBdValidationResult xdna_validate_inst_stream(
    const uint32_t * words,
    size_t           n_words,
    size_t           expected_a_bytes,
    size_t           expected_b_bytes,
    size_t           expected_c_bytes) noexcept {
    XdnaBdValidationResult r;
    try {
        // Version word selects the format: v0.1 (mlir-aie IRON) or v1.0 (T2 / host patched).
        if (words != nullptr && n_words >= txn::HDR_WORDS && (words[0] & 0xFFFFu) == 0x0100u) {
            auto v = std::make_unique<ValidatorV01>(words, n_words, r);
            v->run(expected_a_bytes, expected_b_bytes, expected_c_bytes);
        } else {
            Validator v(words, n_words, r);
            v.run(expected_a_bytes, expected_b_bytes, expected_c_bytes);
        }
    } catch (...) {
        r.ok = false;
        try {
            r.error_msg = "internal error while validating instruction stream";
        } catch (...) {
        }
    }
    return r;
}

void xdna_patch_sequence_addresses(
    std::vector<uint32_t> &                 words,
    const std::vector<XdnaInstPatchPoint> & patches,
    uint64_t                                addr_a,
    uint64_t                                addr_b,
    uint64_t                                addr_c) noexcept {
    const size_t n = words.size();
    for (const XdnaInstPatchPoint & p : patches) {
        if (p.word_offset_lo >= n || p.word_offset_hi >= n) {
            continue;
        }
        const uint64_t base = p.arg_index == 0 ? addr_a : (p.arg_index == 1 ? addr_b : addr_c);
        const uint64_t full = base + p.byte_addend;
        words[p.word_offset_lo] = uint32_t(full & 0xFFFFFFFFull);
        words[p.word_offset_hi] = (words[p.word_offset_hi] & txn::ADDR_HI_FLAGS_MASK) |
                                  uint32_t((full >> 32) & txn::ADDR_HI_MASK);
    }
}

bool xdna_build_or_load_sequence(
    const XdnaDeviceContext &  dev_ctx,
    const XdnaKernelShapeKey & key,
    XdnaInstSequence &         out_seq,
    std::string *              err_out) {
    std::string err;
    try {
        if (dev_ctx.num_cols < key.num_cols) {
            err = fmt_str("device exposes %u columns; the XGEMM sequencer needs %u", dev_ctx.num_cols, unsigned(key.num_cols));
        } else {
            ShapeInfo s;
            if (compute_shape(key, s, err)) {
                const XdnaConfig & cfg = XdnaConfig::get();
                XdnaInstSequence   seq;
                seq.key              = key;
                seq.kernel_name      = "MLIR_AIE";
                const std::string xb = std::string("xgemm_") + s.ti->stem + (key.num_cols == 4 ? "_4c.xclbin" : ".xclbin");
                seq.xclbin_path      = cfg.xclbin_dir.empty() ? xb : (fs::path(cfg.xclbin_dir) / xb).string();
                {
                    std::error_code ec;
                    const std::vector<fs::path> search_dirs = {
                        fs::path(cfg.xclbin_dir),
                        fs::path(cfg.cache_dir) / "kernels",
                        fs::path(cfg.cache_dir),
                    };
                    for (const fs::path & d : search_dirs) {
                        if (d.empty()) continue;
                        const fs::path cand = d / xb;
                        if (fs::is_regular_file(cand, ec)) {
                            seq.xclbin_path = cand.string();
                            break;
                        }
                    }
                }
                seq.expected_a_bytes = s.a_bytes;
                seq.expected_b_bytes = s.b_bytes;
                seq.expected_c_bytes = s.c_bytes;

                // T1: precompiled IRON artifacts (xclbin_dir) take precedence over the cache.
                bool loaded = false;
                for (const std::string & dir : { cfg.xclbin_dir, cfg.cache_dir }) {
                    if (dir.empty()) continue;
                    std::string why;
                    if (try_load_artifact(dir, *s.ti, key, s, seq, why)) {
                        XDNA_LOG(LogLevel::DEBUG, "seq: loaded %s from %s (%zu words, %zu patches)",
                                 artifact_stem(*s.ti, key).c_str(), dir.c_str(), seq.words.size(), seq.patches.size());
                        loaded = true;
                        break;
                    }
                    if (!why.empty()) {
                        XDNA_LOG(LogLevel::WARN, "seq: ignoring artifact %s in %s: %s",
                                 artifact_stem(*s.ti, key).c_str(), dir.c_str(), why.c_str());
                    }
                }

                if (!loaded) {
                    // T2: parameterized C++ BD stream generator.
                    T2Generator gen(key, s);
                    if (gen.generate(seq.words, seq.patches, err)) {
                        const XdnaBdValidationResult vr = xdna_validate_inst_stream(
                            seq.words.data(), seq.words.size(), s.a_bytes, s.b_bytes, s.c_bytes);
                        if (!vr.ok) {
                            err = "internal: generated T2 stream failed static BD check: " + vr.error_msg;
                        } else {
                            persist_artifact(cfg.cache_dir, *s.ti, key, seq);
                            loaded = true;
                        }
                    }
                }

                if (loaded) {
                    out_seq = std::move(seq);
                    return true;
                }
            }
        }
    } catch (const std::exception & e) {
        err = std::string("exception in sequencer: ") + e.what();
    } catch (...) {
        err = "unknown exception in sequencer";
    }
    if (err_out) {
        *err_out = err;
    }
    XDNA_LOG(LogLevel::DEBUG, "seq: build failed: %s", err.c_str());
    return false;
}

} // namespace xdna
