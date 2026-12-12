// ggml-xdna — unit tests for Module 3 (src/xdna-seq.cpp):
//   T2 BD stream generator, 64B patch-point alignment, R-3 48-bit address patching,
//   T1 disk cache roundtrip, and the R-9 static FIFO/BD balance checker.
//
// Standalone build (no CMake):
//   g++ -std=c++20 -DXDNA_SEQ_STANDALONE_TEST -Iinclude -Isrc -I<llama.cpp>/ggml/include
//       -I<llama.cpp>/ggml/src src/xdna-seq.cpp tests/test_seq_validator.cpp
//       <llama.cpp>/build/bin/libggml-base.so -Wl,-rpath,<llama.cpp>/build/bin

#include "xdna_common.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef XDNA_SEQ_STANDALONE_TEST
// Minimal XdnaConfig stub (the real one lives in src/ggml-xdna.cpp).
namespace xdna {
static XdnaConfig & stub_cfg_storage() {
    static XdnaConfig c = XdnaConfig::from_env();
    return c;
}
XdnaConfig XdnaConfig::from_env() {
    XdnaConfig c;
    if (const char * v = std::getenv("GGML_XDNA_CACHE_DIR")) c.cache_dir = v;
    if (const char * v = std::getenv("GGML_XDNA_XCLBIN_DIR")) c.xclbin_dir = v;
    if (const char * v = std::getenv("GGML_XDNA_LOG_LEVEL")) c.log_level = std::atoi(v);
    return c;
}
const XdnaConfig & XdnaConfig::get() { return stub_cfg_storage(); }
void XdnaConfig::reload_from_env() { stub_cfg_storage() = from_env(); }
} // namespace xdna
#endif

using namespace xdna;
namespace fs = std::filesystem;

static int g_checks   = 0;
static int g_failures = 0;

#define CHECK(cond, ...)                                                        \
    do {                                                                        \
        ++g_checks;                                                             \
        if (!(cond)) {                                                          \
            ++g_failures;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s :: ", __FILE__, __LINE__, #cond); \
            std::fprintf(stderr, __VA_ARGS__);                                  \
            std::fprintf(stderr, "\n");                                         \
        }                                                                       \
    } while (0)

static bool contains(const std::string & s, const char * needle) { return s.find(needle) != std::string::npos; }

// ---------------------------------------------------------------------------
// Test-side transaction walker (mirrors the documented format)
// ---------------------------------------------------------------------------
struct OpRef {
    size_t   off;
    uint32_t op;
    size_t   len;
};

static bool walk_ops(const std::vector<uint32_t> & w, std::vector<OpRef> & ops) {
    ops.clear();
    if (w.size() < 4) return false;
    size_t off = 4;
    for (uint32_t i = 0; i < w[2]; ++i) {
        if (off >= w.size()) return false;
        const uint32_t op = w[off] & 0xFF;
        size_t         len;
        switch (op) {
        case 0: len = 6; break;
        case 1: len = w[off + 2] / 4; break;
        case 3:
        case 4: len = 7; break;
        case 5: len = 1; break;
        default:
            if (op < 128) return false;
            len = w[off + 1] / 4;
        }
        if (len == 0) return false;
        ops.push_back({ off, op, len });
        off += len;
    }
    return off == w[3] / 4 && off == w.size();
}

static void remove_op(std::vector<uint32_t> & w, const OpRef & r) {
    w.erase(w.begin() + std::ptrdiff_t(r.off), w.begin() + std::ptrdiff_t(r.off + r.len));
    w[2] -= 1;
    w[3] -= uint32_t(r.len * 4);
}

static void append_noop(std::vector<uint32_t> & w) {
    w.push_back(5u);
    w[2] += 1;
    w[3] += 4;
}

static XdnaBdValidationResult validate(const std::vector<uint32_t> & w, const XdnaInstSequence & s) {
    return xdna_validate_inst_stream(w.data(), w.size(), s.expected_a_bytes, s.expected_b_bytes, s.expected_c_bytes);
}

static const char * stem_of(ggml_type t) {
    switch (t) {
    case GGML_TYPE_BF16: return "bf16";
    case GGML_TYPE_F16: return "f16";
    case GGML_TYPE_Q4_K: return "q4_k";
    case GGML_TYPE_Q6_K: return "q6_k";
    case GGML_TYPE_Q8_0: return "q8_0";
    case GGML_TYPE_Q4_0: return "q4_0";
    case GGML_TYPE_Q5_K: return "q5_k";
    default: return "?";
    }
}

static const ggml_type k_supported[] = {
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_Q5_K,
};

// 48-bit host addresses with non-zero 256B-aligned tensor offsets folded in (R-3)
static constexpr uint64_t ADDR_A = 0x00007F3A1C200000ull;
static constexpr uint64_t ADDR_B = 0x00007E9144000000ull + 0x12300ull;
static constexpr uint64_t ADDR_C = 0x00007D028F600000ull + 0x4100ull;

static void setup_env(const std::string & cache, const std::string & xclbin) {
    setenv("GGML_XDNA_CACHE_DIR", cache.c_str(), 1);
    setenv("GGML_XDNA_XCLBIN_DIR", xclbin.c_str(), 1);
    setenv("GGML_XDNA_LOG_LEVEL", "1", 1);
    XdnaConfig::reload_from_env();
    CHECK(XdnaConfig::get().cache_dir == cache, "config cache_dir not redirected: %s", XdnaConfig::get().cache_dir.c_str());
    CHECK(XdnaConfig::get().xclbin_dir == xclbin, "config xclbin_dir not redirected: %s", XdnaConfig::get().xclbin_dir.c_str());
}

// ---------------------------------------------------------------------------
static void test_dtype_support() {
    for (ggml_type t : k_supported) {
        CHECK(xdna_dtype_supported_by_npu(t), "%s should be supported", ggml_type_name(t));
        // n_core = 32 rows makes every column slice 64B aligned
        CHECK((32 * ggml_type_size(t)) % 64 == 0, "%s: 32*type_size=%zu not 64B aligned", ggml_type_name(t),
              32 * ggml_type_size(t));
    }
    for (ggml_type t : { GGML_TYPE_F32, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_Q2_K, GGML_TYPE_Q3_K, GGML_TYPE_IQ4_XS,
                         GGML_TYPE_Q8_K, GGML_TYPE_I32 }) {
        CHECK(!xdna_dtype_supported_by_npu(t), "%s should NOT be supported", ggml_type_name(t));
    }
}

static void test_shape(ggml_type t, uint32_t M, uint32_t N, uint32_t K) {
    XdnaDeviceContext  dev;
    XdnaKernelShapeKey key;
    key.wtype    = t;
    key.M_padded = M;
    key.N_padded = N;
    key.K        = K;

    // R-5 Wave 2 geometry: Q6_K uses n_core = 16 (N_macro = 128) so its
    // double-buffered B_raw stays <= 64 KB L1, and odd (K/256) needs the
    // 2-row coalesced ShimDMA. Every other type keeps n_core = 32 / N = 256.
    const uint32_t n_core   = (t == GGML_TYPE_Q6_K) ? XDNA_TILE_N_Q6K : XDNA_TILE_N;
    const uint32_t n_step   = n_core * XDNA_ARRAY_COLS;
    const bool     coalesce = (t == GGML_TYPE_Q6_K) && ((K / 256) % 2 != 0);
    key.num_cols    = 8;
    key.coalesce_2r = coalesce;

    XdnaInstSequence seq;
    std::string      err;
    const bool       ok = xdna_build_or_load_sequence(dev, key, seq, &err);
    CHECK(ok, "%s M=%u N=%u K=%u build failed: %s", ggml_type_name(t), M, N, K, err.c_str());
    if (!ok) return;

    const size_t blck = size_t(ggml_blck_size(t)), ts = ggml_type_size(t);
    const size_t row_bytes = (K / blck) * ts;
    const size_t a = size_t(M) * K * 2, b = row_bytes * N, c = size_t(M) * N * 4;
    CHECK(seq.expected_a_bytes == a, "expected_a %zu != %zu", seq.expected_a_bytes, a);
    CHECK(seq.expected_b_bytes == b, "expected_b %zu != %zu", seq.expected_b_bytes, b);
    CHECK(seq.expected_c_bytes == c, "expected_c %zu != %zu", seq.expected_c_bytes, c);
    CHECK(seq.key == key, "key mismatch");
    CHECK(seq.kernel_name == "MLIR_AIE", "kernel_name %s", seq.kernel_name.c_str());
    const std::string want_xclbin = std::string("xgemm_") + stem_of(t) + ".xclbin";
    CHECK(fs::path(seq.xclbin_path).filename() == want_xclbin, "xclbin_path %s", seq.xclbin_path.c_str());

    const uint32_t m_tile = M == 32 ? 32 : 64, m_tiles = M / m_tile, n_groups = N / n_step;
    // A coalesced B BD covers 2 * n_core rows on an even column, so only half
    // the columns are used per group.
    const uint32_t b_per_group = coalesce ? (n_core == 0 ? 0 : 4) : 8;
    const size_t   want_patches = size_t(n_groups) * (size_t(b_per_group) + size_t(m_tiles) * 9);
    CHECK(seq.patches.size() == want_patches, "patches %zu != %zu", seq.patches.size(), want_patches);

    std::set<uint64_t> got[3], want[3];
    for (uint32_t g = 0; g < n_groups; ++g) {
        for (uint32_t col = 0; col < 8; ++col) {
            if (coalesce && (col % 2 != 0)) continue; // even columns only
            want[1].insert(uint64_t(g * n_step + n_core * col) * row_bytes);
        }
        for (uint32_t mt = 0; mt < m_tiles; ++mt) {
            want[0].insert(uint64_t(mt) * m_tile * K * 2);
            for (uint32_t col = 0; col < 8; ++col) {
                want[2].insert((uint64_t(mt) * m_tile * N + g * n_step + n_core * col) * 4);
            }
        }
    }
    std::set<uint32_t> patch_words;
    for (const XdnaInstPatchPoint & p : seq.patches) {
        CHECK(p.byte_addend % 64 == 0, "%s: byte_addend 0x%" PRIx64 " (arg %u) not 64B aligned", ggml_type_name(t),
              p.byte_addend, unsigned(p.arg_index));
        CHECK(p.arg_index <= 2, "arg_index %u", unsigned(p.arg_index));
        CHECK(p.word_offset_lo < seq.words.size() && p.word_offset_hi == p.word_offset_lo + 1, "patch offsets %u/%u",
              p.word_offset_lo, p.word_offset_hi);
        if (p.arg_index > 2 || p.word_offset_lo == 0 || p.word_offset_hi >= seq.words.size()) continue;
        got[p.arg_index].insert(p.byte_addend);
        patch_words.insert(p.word_offset_lo);
        patch_words.insert(p.word_offset_hi);
        // BD length word precedes the address-lo word
        const size_t len_bytes = size_t(seq.words[p.word_offset_lo - 1]) * 4;
        const size_t want_len  = p.arg_index == 0 ? size_t(m_tile) * K * 2
                               : p.arg_index == 1 ? (coalesce ? size_t(2) * n_core * row_bytes
                                                              : size_t(n_core) * row_bytes)
                                                  : size_t(m_tile) * n_core * 4;
        CHECK(len_bytes == want_len, "arg %u BD length %zu != %zu", unsigned(p.arg_index), len_bytes, want_len);
        // template stores the addend as if base == 0
        const uint64_t tmpl = uint64_t(seq.words[p.word_offset_lo]) | (uint64_t(seq.words[p.word_offset_hi] & 0x1FFFFFFF) << 32);
        CHECK(tmpl == p.byte_addend, "template addr 0x%" PRIx64 " != addend", tmpl);
    }
    for (int i = 0; i < 3; ++i) CHECK(got[i] == want[i], "%s arg %d addend set mismatch (%zu vs %zu)", ggml_type_name(t), i, got[i].size(), want[i].size());

    std::vector<OpRef> ops;
    CHECK(walk_ops(seq.words, ops), "test walker failed on T2 stream");

    // unpatched template validates
    XdnaBdValidationResult vr = validate(seq.words, seq);
    CHECK(vr.ok, "%s M=%u N=%u K=%u unpatched: %s", ggml_type_name(t), M, N, K, vr.error_msg.c_str());
    CHECK(vr.shim_s2mm_bytes == c, "s2mm %zu != %zu", vr.shim_s2mm_bytes, c);
    CHECK(vr.shim_mm2s_bytes == size_t(n_groups) * a + b, "mm2s %zu != %zu", vr.shim_mm2s_bytes, size_t(n_groups) * a + b);
    CHECK(vr.lock_acquires == vr.lock_releases && vr.lock_acquires == want_patches, "locks %u/%u", vr.lock_acquires,
          vr.lock_releases);
    CHECK(vr.bd_count == want_patches, "bd_count %u", vr.bd_count);

    // patched stream (48-bit host addresses + tensor offsets)
    std::vector<uint32_t> pw = seq.words;
    xdna_patch_sequence_addresses(pw, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    for (const XdnaInstPatchPoint & p : seq.patches) {
        if (p.word_offset_hi >= pw.size()) continue;
        const uint64_t base = p.arg_index == 0 ? ADDR_A : p.arg_index == 1 ? ADDR_B : ADDR_C;
        const uint64_t addr = uint64_t(pw[p.word_offset_lo]) | (uint64_t(pw[p.word_offset_hi] & 0x1FFFFFFF) << 32);
        CHECK(addr == base + p.byte_addend, "patched addr 0x%" PRIx64 " != 0x%" PRIx64, addr, base + p.byte_addend);
        CHECK((pw[p.word_offset_hi] & 0xE0000000u) == 0, "flag bits set");
        CHECK(addr > 0xFFFFFFFFull && (addr & 63) == 0, "48-bit addr 0x%" PRIx64, addr);
    }
    size_t changed_elsewhere = 0;
    for (size_t i = 0; i < pw.size(); ++i) {
        if (!patch_words.count(uint32_t(i)) && pw[i] != seq.words[i]) ++changed_elsewhere;
    }
    CHECK(changed_elsewhere == 0, "patcher touched %zu non-patch words", changed_elsewhere);
    vr = validate(pw, seq);
    CHECK(vr.ok, "%s M=%u N=%u K=%u patched: %s", ggml_type_name(t), M, N, K, vr.error_msg.c_str());
    CHECK(vr.shim_mm2s_bytes == size_t(n_groups) * a + b && vr.shim_s2mm_bytes == c, "patched totals");

    // re-patching (new dispatch, new addresses) is exact and idempotent
    xdna_patch_sequence_addresses(pw, seq.patches, ADDR_A + 0x100000, ADDR_B + 0x40, ADDR_C + 0x200);
    xdna_patch_sequence_addresses(pw, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    std::vector<uint32_t> pw2 = seq.words;
    xdna_patch_sequence_addresses(pw2, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    CHECK(pw == pw2, "re-patch not idempotent");
}

static void test_patch_flags_and_bounds() {
    XdnaDeviceContext  dev;
    XdnaKernelShapeKey key{ GGML_TYPE_Q4_K, 64, 256, 512 };
    XdnaInstSequence   seq;
    std::string        err;
    CHECK(xdna_build_or_load_sequence(dev, key, seq, &err), "build: %s", err.c_str());
    if (seq.patches.empty()) return;
    std::vector<uint32_t> w  = seq.words;
    const auto &          p0 = seq.patches[0];
    w[p0.word_offset_hi] |= 0xA0000000u; // upper BD flag bits (61..63)
    xdna_patch_sequence_addresses(w, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    CHECK((w[p0.word_offset_hi] & 0xE0000000u) == 0xA0000000u, "flag bits not preserved: 0x%08x", w[p0.word_offset_hi]);
    const uint64_t base = p0.arg_index == 0 ? ADDR_A : p0.arg_index == 1 ? ADDR_B : ADDR_C;
    const uint64_t addr = uint64_t(w[p0.word_offset_lo]) | (uint64_t(w[p0.word_offset_hi] & 0x1FFFFFFF) << 32);
    CHECK(addr == base + p0.byte_addend, "addr with flags wrong");
    // flags are ignored for address purposes by the validator
    CHECK(validate(w, seq).ok, "flags broke validation: %s", validate(w, seq).error_msg.c_str());

    // out-of-range patch points are skipped silently
    std::vector<XdnaInstPatchPoint> bad = { { 1u << 30, 3, 1, 0 }, { 3, 1u << 30, 0, 64 } };
    std::vector<uint32_t>           w2  = seq.words;
    xdna_patch_sequence_addresses(w2, bad, ADDR_A, ADDR_B, ADDR_C);
    CHECK(w2 == seq.words, "out-of-range patch modified words");
    std::vector<uint32_t> empty;
    xdna_patch_sequence_addresses(empty, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    CHECK(empty.empty(), "empty vector patched");
}

static void test_invalid_keys() {
    XdnaDeviceContext dev;
    struct Case {
        ggml_type t;
        uint32_t  M, N, K;
        const char * why;
    } cases[] = {
        { GGML_TYPE_Q4_K, 64, 256, 320, "K not multiple of 256 for K-quant" },
        { GGML_TYPE_Q6_K, 64, 256, 128, "K < 256 for Q6_K" },
        { GGML_TYPE_Q4_0, 64, 256, 96, "K not multiple of 64" },
        { GGML_TYPE_BF16, 64, 256, 0, "K == 0" },
        { GGML_TYPE_BF16, 64, 300, 256, "N not multiple of 256" },
        { GGML_TYPE_BF16, 64, 0, 256, "N == 0" },
        { GGML_TYPE_BF16, 96, 256, 256, "M not 32 / multiple of 64" },
        { GGML_TYPE_BF16, 0, 256, 256, "M == 0" },
        { GGML_TYPE_BF16, 16, 256, 256, "M == 16" },
        { GGML_TYPE_F32, 64, 256, 256, "F32 unsupported" },
        { GGML_TYPE_Q5_0, 64, 256, 256, "Q5_0 unsupported" },
    };
    for (const Case & cs : cases) {
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ cs.t, cs.M, cs.N, cs.K }, seq, &err);
        CHECK(!ok && !err.empty(), "expected rejection: %s", cs.why);
    }
    XdnaDeviceContext dev4;
    dev4.num_cols = 4;
    XdnaInstSequence seq;
    std::string      err;
    CHECK(!xdna_build_or_load_sequence(dev4, XdnaKernelShapeKey{ GGML_TYPE_BF16, 64, 256, 256 }, seq, &err),
          "4-column device must be rejected");
    CHECK(!xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ GGML_TYPE_BF16, 64, 300, 256 }, seq, nullptr),
          "rejection with null err_out");
}

// ---------------------------------------------------------------------------
static std::vector<uint32_t> read_words(const fs::path & p) {
    std::ifstream         f(p, std::ios::binary);
    std::vector<char>     bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    std::vector<uint32_t> w(bytes.size() / 4);
    if (!w.empty()) std::memcpy(w.data(), bytes.data(), w.size() * 4);
    return w;
}

static void write_words(const fs::path & p, const std::vector<uint32_t> & w) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(reinterpret_cast<const char *>(w.data()), std::streamsize(w.size() * 4));
}

static void write_meta(const fs::path & p, const char * generator, const char * stem, const XdnaKernelShapeKey & k,
                       size_t n_words, const XdnaInstSequence & s, const std::vector<XdnaInstPatchPoint> & patches) {
    std::ofstream f(p, std::ios::trunc);
    f << "xdna-seqmeta 1\ngenerator " << generator << "\nstem " << stem << "\nM_padded " << k.M_padded
      << "\nN_padded " << k.N_padded << "\nK " << k.K << "\nn_words " << n_words << "\nexpected_a "
      << s.expected_a_bytes << "\nexpected_b " << s.expected_b_bytes << "\nexpected_c " << s.expected_c_bytes
      << "\nn_patches " << patches.size() << "\n";
    for (const auto & pp : patches) {
        f << "patch " << pp.word_offset_lo << ' ' << pp.word_offset_hi << ' ' << unsigned(pp.arg_index) << ' '
          << pp.byte_addend << "\n";
    }
    f << "end\n";
}

static bool same_patches(const std::vector<XdnaInstPatchPoint> & a, const std::vector<XdnaInstPatchPoint> & b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].word_offset_lo != b[i].word_offset_lo || a[i].word_offset_hi != b[i].word_offset_hi ||
            a[i].arg_index != b[i].arg_index || a[i].byte_addend != b[i].byte_addend) {
            return false;
        }
    }
    return true;
}

static void test_t1_cache_roundtrip(const fs::path & root, const fs::path & restore_cache, const fs::path & restore_xclbin) {
    const fs::path cache  = root / "cache";
    const fs::path xclbin = root / "xclbin";
    fs::create_directories(xclbin);
    setup_env(cache.string(), xclbin.string());

    XdnaDeviceContext        dev;
    const XdnaKernelShapeKey key{ GGML_TYPE_Q6_K, 128, 512, 1024 };
    const fs::path           bin  = cache / "xgemm_q6_k_m128_n512_k1024.bin";
    const fs::path           meta = cache / "xgemm_q6_k_m128_n512_k1024.seqmeta";
    std::string              err;

    XdnaInstSequence s1;
    CHECK(xdna_build_or_load_sequence(dev, key, s1, &err), "build1: %s", err.c_str());
    CHECK(fs::exists(bin) && fs::exists(meta), "cache files not persisted in %s", cache.c_str());
    CHECK(read_words(bin) == s1.words, "persisted .bin != generated words");
    CHECK(fs::path(s1.xclbin_path) == xclbin / "xgemm_q6_k.xclbin", "xclbin_path %s", s1.xclbin_path.c_str());

    XdnaInstSequence s2;
    CHECK(xdna_build_or_load_sequence(dev, key, s2, &err), "build2: %s", err.c_str());
    CHECK(s2.words == s1.words && same_patches(s2.patches, s1.patches), "cache roundtrip mismatch");

    // valid tamper (extra NOOP) proves the second-level load really comes from the cache
    std::vector<uint32_t> tampered = s1.words;
    append_noop(tampered);
    write_words(bin, tampered);
    write_meta(meta, "t2v1", "q6_k", key, tampered.size(), s1, s1.patches);
    XdnaInstSequence s3;
    CHECK(xdna_build_or_load_sequence(dev, key, s3, &err), "build3: %s", err.c_str());
    CHECK(s3.words == tampered, "cache load did not return the cached (tampered) stream");
    CHECK(same_patches(s3.patches, s1.patches), "cached patches mismatch");

    // corrupt magic -> rejected by static check, regenerated by T2 and re-persisted
    std::vector<uint32_t> corrupt = tampered;
    corrupt[0] ^= 0xFFu;
    write_words(bin, corrupt);
    XdnaInstSequence s4;
    CHECK(xdna_build_or_load_sequence(dev, key, s4, &err), "build4: %s", err.c_str());
    CHECK(s4.words == s1.words, "corrupt cache was not replaced by T2 regeneration");
    CHECK(read_words(bin) == s1.words, "regenerated stream not re-persisted");

    // n_words / file-size mismatch -> rejected
    write_meta(meta, "t2v1", "q6_k", key, s1.words.size() + 7, s1, s1.patches);
    XdnaInstSequence s4b;
    CHECK(xdna_build_or_load_sequence(dev, key, s4b, &err) && s4b.words == s1.words, "size-mismatch meta not rejected");

    // external IRON artifact in xclbin_dir takes precedence
    std::vector<uint32_t> ext = s1.words;
    append_noop(ext);
    append_noop(ext);
    write_words(xclbin / "xgemm_q6_k_m128_n512_k1024.bin", ext);
    write_meta(xclbin / "xgemm_q6_k_m128_n512_k1024.seqmeta", "iron", "q6_k", key, ext.size(), s1, s1.patches);
    XdnaInstSequence s5;
    CHECK(xdna_build_or_load_sequence(dev, key, s5, &err), "build5: %s", err.c_str());
    CHECK(s5.words == ext, "external IRON artifact did not take precedence");

    // external artifact with a misaligned patch addend -> ignored, cache wins
    std::vector<XdnaInstPatchPoint> badp = s1.patches;
    badp[0].byte_addend += 32;
    write_meta(xclbin / "xgemm_q6_k_m128_n512_k1024.seqmeta", "iron", "q6_k", key, ext.size(), s1, badp);
    XdnaInstSequence s6;
    CHECK(xdna_build_or_load_sequence(dev, key, s6, &err), "build6: %s", err.c_str());
    CHECK(s6.words == s1.words, "misaligned external artifact not rejected");

    // external artifact with an unbalanced stream (dropped lock release) -> ignored
    std::vector<OpRef> ops;
    std::vector<uint32_t> unb = s1.words;
    if (walk_ops(unb, ops)) {
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            if (it->op == 0xA1) { remove_op(unb, *it); break; }
        }
    }
    write_words(xclbin / "xgemm_q6_k_m128_n512_k1024.bin", unb);
    write_meta(xclbin / "xgemm_q6_k_m128_n512_k1024.seqmeta", "iron", "q6_k", key, unb.size(), s1, s1.patches);
    XdnaInstSequence s7;
    CHECK(xdna_build_or_load_sequence(dev, key, s7, &err), "build7: %s", err.c_str());
    CHECK(s7.words == s1.words, "unbalanced external artifact not rejected");

    // stale generator tag (pre-t2v1 encoding) is regenerated even though it would validate
    write_words(bin, tampered);
    write_meta(meta, "t2", "q6_k", key, tampered.size(), s1, s1.patches);
    fs::remove(xclbin / "xgemm_q6_k_m128_n512_k1024.bin");
    XdnaInstSequence s7b;
    CHECK(xdna_build_or_load_sequence(dev, key, s7b, &err) && s7b.words == s1.words, "stale generator tag not rejected");

    // patch point aimed at a BD length word -> rejected once patches are applied
    std::vector<XdnaInstPatchPoint> aimed = s1.patches;
    aimed[0].word_offset_lo -= 1;
    aimed[0].word_offset_hi -= 1;
    write_meta(meta, "t2v1", "q6_k", key, s1.words.size(), s1, aimed);
    XdnaInstSequence s7c;
    CHECK(xdna_build_or_load_sequence(dev, key, s7c, &err) && same_patches(s7c.patches, s1.patches),
          "patch point aimed at a length word not rejected");

    // unwritable cache dir is non-fatal; missing xclbin dir only affects xclbin_path
    const fs::path no_xclbin = root / "no_such_xclbin_dir";
    setup_env("/proc/xdna_w1_unwritable/cache", no_xclbin.string());
    XdnaInstSequence s8;
    CHECK(xdna_build_or_load_sequence(dev, key, s8, &err), "build8 (unwritable cache): %s", err.c_str());
    CHECK(s8.words == s1.words, "unwritable-cache build differs");
    CHECK(fs::path(s8.xclbin_path) == no_xclbin / "xgemm_q6_k.xclbin", "xclbin_path: %s", s8.xclbin_path.c_str());

    setup_env(restore_cache.string(), restore_xclbin.string());
}

// ---------------------------------------------------------------------------
static void test_negative_gates() {
    XdnaDeviceContext        dev;
    const XdnaKernelShapeKey key{ GGML_TYPE_BF16, 128, 512, 1024 };
    XdnaInstSequence         seq;
    std::string              err;
    CHECK(xdna_build_or_load_sequence(dev, key, seq, &err), "build: %s", err.c_str());
    std::vector<uint32_t> good = seq.words;
    xdna_patch_sequence_addresses(good, seq.patches, ADDR_A, ADDR_B, ADDR_C);
    CHECK(validate(good, seq).ok, "baseline must validate");
    std::vector<OpRef> ops;
    CHECK(walk_ops(good, ops), "walker");

    const XdnaInstPatchPoint * pa = nullptr, * pb = nullptr, * pc = nullptr;
    for (const auto & p : seq.patches) {
        if (p.arg_index == 0 && !pa) pa = &p;
        if (p.arg_index == 1 && !pb) pb = &p;
        if (p.arg_index == 2 && !pc) pc = &p;
    }
    CHECK(pa && pb && pc, "need A/B/C patches");
    if (!pa || !pb || !pc) return;

    // (a) truncated word stream
    {
        auto r = xdna_validate_inst_stream(good.data(), good.size() - 5, seq.expected_a_bytes, seq.expected_b_bytes,
                                           seq.expected_c_bytes);
        CHECK(!r.ok && contains(r.error_msg, "truncated"), "(a) truncated: %s", r.error_msg.c_str());
        std::printf("  gate (a) -> %s\n", r.error_msg.c_str());
        r = xdna_validate_inst_stream(good.data(), 3, 1, 1, 1);
        CHECK(!r.ok && contains(r.error_msg, "truncated"), "(a) short header: %s", r.error_msg.c_str());
        r = xdna_validate_inst_stream(nullptr, 0, 1, 1, 1);
        CHECK(!r.ok && contains(r.error_msg, "null"), "(a) null: %s", r.error_msg.c_str());
        // header made consistent with the shorter buffer: last packet runs past the end
        std::vector<uint32_t> t(good.begin(), good.end() - 2);
        t[3] = uint32_t(t.size() * 4);
        r    = validate(t, seq);
        CHECK(!r.ok && contains(r.error_msg, "truncated"), "(a) truncated packet: %s", r.error_msg.c_str());
    }
    // (b) unaligned patched address (addr_b + 32)
    {
        std::vector<uint32_t> w = seq.words;
        xdna_patch_sequence_addresses(w, seq.patches, ADDR_A, ADDR_B + 32, ADDR_C);
        auto r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "64-byte aligned"), "(b) unaligned: %s", r.error_msg.c_str());
        std::printf("  gate (b) -> %s\n", r.error_msg.c_str());
    }
    // (c) corrupted BD transfer length vs expected_c_bytes
    {
        std::vector<uint32_t> w = good;
        w[pc->word_offset_lo - 1] += 1;
        auto r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "S2MM byte total"), "(c) length: %s", r.error_msg.c_str());
        std::printf("  gate (c) -> %s\n", r.error_msg.c_str());
        // and an A-length corruption trips the MM2S gate
        w = good;
        w[pa->word_offset_lo - 1] -= 16;
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "MM2S byte total"), "(c') A length: %s", r.error_msg.c_str());
    }
    // (d) dropped lock release -> lock imbalance
    {
        std::vector<uint32_t> w = good;
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            if (it->op == 0xA1) { remove_op(w, *it); break; }
        }
        CHECK(w.size() + 3 == good.size(), "release op not removed");
        auto r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "unbalanced lock"), "(d) lock: %s", r.error_msg.c_str());
        std::printf("  gate (d) -> %s\n", r.error_msg.c_str());
        CHECK(r.lock_acquires == r.lock_releases + 1, "(d) counts %u/%u", r.lock_acquires, r.lock_releases);
        // dropping a release in the middle of the stream is also caught
        w = good;
        for (const auto & o : ops) {
            if (o.op == 0xA1) { remove_op(w, o); break; }
        }
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "lock"), "(d') middle lock: %s", r.error_msg.c_str());
    }
    // (e) out-of-range column 9
    {
        std::vector<uint32_t> w = good;
        const uint32_t ri = pb->word_offset_lo - 3; // BLOCKWRITE RegOff word
        w[ri] = (w[ri] & ~(0x7Fu << 25)) | (9u << 25);
        auto r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "column index 9"), "(e) col 9 BD: %s", r.error_msg.c_str());
        std::printf("  gate (e) -> %s\n", r.error_msg.c_str());
        // lock op and TCT sync with column 9
        for (uint32_t opc : { 0xA0u, 128u }) {
            w = good;
            for (const auto & o : ops) {
                if (o.op != opc) continue;
                if (opc == 0xA0) w[o.off] = (w[o.off] & ~0xFF00u) | (9u << 8);
                else w[o.off + 2] = (w[o.off + 2] & ~0xFF0000u) | (9u << 16);
                break;
            }
            r = validate(w, seq);
            CHECK(!r.ok && contains(r.error_msg, "column index 9"), "(e) col 9 op %u: %s", opc, r.error_msg.c_str());
        }
    }
    // extra gates
    {
        std::vector<uint32_t> w = good;
        w[0] = (w[0] & ~0xFFFFu) | 0x0002u; // version 2.0
        auto r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "magic"), "bad magic: %s", r.error_msg.c_str());

        w = good;
        w[ops[0].off] = (w[ops[0].off] & ~0xFFu) | 0x42u;
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "opcode"), "unknown opcode: %s", r.error_msg.c_str());

        w = good;
        w[pb->word_offset_lo - 1] = 0;
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "zero-length"), "zero length: %s", r.error_msg.c_str());

        // duplicated TCT: waits for a task that was never issued -> hang
        w = good;
        for (const auto & o : ops) {
            if (o.op == 128) {
                std::vector<uint32_t> tct(w.begin() + std::ptrdiff_t(o.off), w.begin() + std::ptrdiff_t(o.off + o.len));
                w.insert(w.begin() + std::ptrdiff_t(o.off), tct.begin(), tct.end());
                w[2] += 1;
                w[3] += uint32_t(o.len * 4);
                break;
            }
        }
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "hang"), "dup TCT: %s", r.error_msg.c_str());

        // dropped TCT: the task is never awaited (or its BD is rewritten in flight)
        w = good;
        for (auto it = ops.rbegin(); it != ops.rend(); ++it) {
            if (it->op == 128) { remove_op(w, *it); break; }
        }
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "unsynchronized"), "dropped TCT: %s", r.error_msg.c_str());

        // custom op with Size == 0 must not loop forever
        w = good;
        w[ops[0].off + 1] = 0;
        r = validate(w, seq);
        CHECK(!r.ok, "custom Size 0 accepted");

        // BD without Valid_BD
        w = good;
        w[pb->word_offset_lo + 6] = 0; // BD w7 (control)
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "Valid_BD"), "invalid BD: %s", r.error_msg.c_str());

        // trailing garbage after NumOps
        w = good;
        w.push_back(5u);
        w[3] += 4;
        r = validate(w, seq);
        CHECK(!r.ok && contains(r.error_msg, "trailing"), "trailing: %s", r.error_msg.c_str());

        // expected_a == 0 handled without dividing by zero
        r = xdna_validate_inst_stream(good.data(), good.size(), 0, seq.expected_b_bytes, seq.expected_c_bytes);
        CHECK(!r.ok, "a==0 accepted");
    }
}

// ---------------------------------------------------------------------------
// R-5 Wave 2: Q6_K n_core=16, 2-row coalesced ShimDMA, 4-column partition and
// accumulate_c APR cache-key isolation.
// ---------------------------------------------------------------------------

// Returns the maximum ShimDMA column index referenced anywhere in the stream,
// walking every documented op form (WRITE / BLOCKWRITE / MASK* / TCT / lock /
// DDR_PATCH). Used to prove a 4-column partition never touches column >= 4.
static int max_touched_column(const std::vector<uint32_t> & w) {
    std::vector<OpRef> ops;
    if (!walk_ops(w, ops)) return -1;
    int mx = -1;
    auto note = [&](uint32_t col) {
        if (int(col) > mx) mx = int(col);
    };
    for (const OpRef & r : ops) {
        const uint32_t hdr = w[r.off];
        const uint32_t op  = hdr & 0xFF;
        switch (op) {
        case 0: // OP_WRITE: header col + RegOff low word col bits
            note((hdr >> 8) & 0xFF);
            note(w[r.off + 2] >> 25);
            break;
        case 1: // OP_BLOCKWRITE: RegOff is a single word (col<<25)
            note((hdr >> 8) & 0xFF);
            note(w[r.off + 1] >> 25);
            break;
        case 3:
        case 4: // MASKWRITE / MASKPOLL: RegOff split lo/hi
            note((hdr >> 8) & 0xFF);
            note((uint64_t(w[r.off + 2]) | (uint64_t(w[r.off + 3]) << 32)) >> 25);
            break;
        case 0xA0:
        case 0xA1: // lock ops carry the tile in the header
            note((hdr >> 8) & 0xFF);
            break;
        case 128: // TCT: payload[0] = dir | row<<8 | col<<16
            note((w[r.off + 2] >> 16) & 0xFF);
            note((w[r.off + 3] >> 16) & 0xFF); // col_num only widens the span
            break;
        case 129: // DDR_PATCH: regaddr is a 64-bit col<<25 address
            note((uint64_t(w[r.off + 2]) | (uint64_t(w[r.off + 3]) << 32)) >> 25);
            break;
        default:
            break;
        }
    }
    return mx;
}

// Q6_K uses n_core = 16 (N_macro = 128) so that double-buffered B_raw stays
// <= 64 KB L1. This pins the geometry and validates the generated stream.
static void test_q6k_n_core_16() {
    std::printf("  Q6_K n_core=16 geometry\n");
    XdnaDeviceContext dev;

    for (uint32_t N : { 128u, 256u, 384u, 512u }) {
        XdnaInstSequence seq;
        std::string      err;
        // K = 512 (2 blocks, even) keeps coalescing off so this isolates n_core.
        const XdnaKernelShapeKey key{ GGML_TYPE_Q6_K, 64, N, 512 };
        CHECK(xdna_build_or_load_sequence(dev, key, seq, &err),
              "Q6_K n_core=16 N=%u build: %s", N, err.c_str());
        if (seq.words.empty()) continue;

        CHECK(seq.expected_a_bytes == size_t(64) * 512 * 2, "Q6_K N=%u A bytes", N);
        CHECK(seq.expected_b_bytes == size_t(210 * 2) * N, "Q6_K N=%u B bytes (row_bytes=%zu)",
              N, ggml_row_size(GGML_TYPE_Q6_K, 512));
        CHECK(seq.expected_c_bytes == size_t(64) * N * 4, "Q6_K N=%u C bytes", N);

        // n_groups = N / 128, each contributing 8 B-patches (one per column).
        const uint32_t n_groups = N / XDNA_N_STEP_Q6K;
        size_t         b_patches = 0;
        for (const auto & p : seq.patches) {
            if (p.arg_index == 1) ++b_patches;
        }
        CHECK(b_patches == size_t(n_groups) * 8, "Q6_K N=%u B-patches %zu != %u", N, b_patches,
              n_groups * 8);

        // Every B column slice is 16 rows, 64B aligned because 16*210 = 3360 = 52.5*64 is
        // NOT aligned -- the sequencer must therefore keep the *column base* aligned via
        // the n_core stride (16 * row_bytes); assert each addend is 64B aligned.
        for (const auto & p : seq.patches) {
            if (p.arg_index == 1) {
                CHECK(p.byte_addend % 64 == 0,
                      "Q6_K N=%u B addend 0x%" PRIx64 " not 64B aligned", N, p.byte_addend);
            }
        }

        const XdnaBdValidationResult vr = validate(seq.words, seq);
        CHECK(vr.ok, "Q6_K N=%u static check: %s", N, vr.error_msg.c_str());
    }

    // N_padded not a multiple of the Q6_K macro-N (128) must be rejected.
    for (uint32_t bad_n : { 64u, 192u, 320u }) {
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(
            dev, XdnaKernelShapeKey{ GGML_TYPE_Q6_K, 64, bad_n, 512 }, seq, &err);
        CHECK(!ok && !err.empty(), "Q6_K rejects N_padded=%u (not a multiple of 128)", bad_n);
    }

    // Non-Q6_K types still require the 256-wide macro-N.
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(
            dev, XdnaKernelShapeKey{ t, 64, 128, 256 }, seq, &err);
        CHECK(!ok, "%s rejects N_padded=128 (needs 256)", ggml_type_name(t));
    }
}

// Q6_K with odd (K/256) must use the 2-row coalesced ShimDMA (2*nb1 % 4 == 0),
// and without coalesce_2r it must be rejected. Covers Qwen3-30B-A3B (K=768) and
// Gemma-3-12B (K=3840).
static void test_q6k_coalesce_2r() {
    std::printf("  Q6_K odd-(K/256) 2-row coalesced ShimDMA\n");
    XdnaDeviceContext dev;

    struct Case { uint32_t K; const char * model; };
    const Case cases[] = {
        { 768,  "Qwen3-30B-A3B" },
        { 3840, "Gemma-3-12B" },
    };

    for (const Case & c : cases) {
        const uint32_t kblocks = c.K / 256;
        CHECK(kblocks % 2 == 1, "%s K=%u has odd K/256 (=%u)", c.model, c.K, kblocks);

        // Without coalescing: rejected.
        {
            XdnaInstSequence seq;
            std::string      err;
            const bool ok = xdna_build_or_load_sequence(
                dev, XdnaKernelShapeKey{ GGML_TYPE_Q6_K, 64, 256, c.K, 8, false, false }, seq, &err);
            CHECK(!ok && contains(err, "coalesce_2r"),
                  "%s K=%u without coalesce rejected (%s)", c.model, c.K, err.c_str());
        }

        // With coalescing: accepted, stream validates, and the B BDs describe
        // 2-row pairs (length = 2 * row_bytes) on even columns only.
        XdnaInstSequence seq;
        std::string      err;
        CHECK(xdna_build_or_load_sequence(
                  dev, XdnaKernelShapeKey{ GGML_TYPE_Q6_K, 64, 256, c.K, 8, true, false }, seq, &err),
              "%s K=%u coalesce_2r build: %s", c.model, c.K, err.c_str());
        if (seq.words.empty()) continue;

        const size_t row_bytes = ggml_row_size(GGML_TYPE_Q6_K, c.K);
        CHECK(row_bytes == size_t(kblocks) * 210, "%s row_bytes=%zu", c.model, row_bytes);
        CHECK(seq.expected_b_bytes == row_bytes * 256, "%s K=%u B bytes", c.model, c.K);

        // Only 4 B-patches per N-macro group (even columns 0,2,4,6 stream pairs).
        const uint32_t n_groups = 256 / XDNA_N_STEP_Q6K; // 2
        size_t         b_patches = 0;
        for (const auto & p : seq.patches) {
            if (p.arg_index == 1) ++b_patches;
        }
        CHECK(b_patches == size_t(n_groups) * 4, "%s K=%u coalesced B-patches %zu != %u",
              c.model, c.K, b_patches, n_groups * 4);

        // Each coalesced B BD streams one even column's 32 rows as 16 two-row
        // pairs (d1 = 16, d1_stride = pair_bytes), so its length word covers
        // 2 * n_core * row_bytes and the byte addend stays 64B aligned.
        const size_t pair_bytes = 2 * row_bytes;
        for (const auto & p : seq.patches) {
            if (p.arg_index != 1) continue;
            const size_t len_bytes = size_t(seq.words[p.word_offset_lo - 1]) * 4;
            CHECK(len_bytes == 2 * XDNA_TILE_N_Q6K * row_bytes,
                  "%s K=%u coalesced BD len %zu != %zu", c.model, c.K, len_bytes,
                  2 * XDNA_TILE_N_Q6K * row_bytes);
            CHECK(p.byte_addend % 64 == 0, "%s K=%u coalesced addend not 64B aligned", c.model, c.K);
        }

        // The B dimension words must describe 16 row-pairs of pair_bytes each
        // (this is what makes the 2-row coalescing legal for odd K/256).
        CHECK(pair_bytes == size_t(kblocks) * 2 * 210,
              "%s pair_bytes %zu != 2 * %u blocks * 210", c.model, pair_bytes, kblocks);

        const XdnaBdValidationResult vr = validate(seq.words, seq);
        CHECK(vr.ok, "%s K=%u coalesced static check: %s", c.model, c.K, vr.error_msg.c_str());

        // Patched stream must still validate.
        std::vector<uint32_t> pw = seq.words;
        xdna_patch_sequence_addresses(pw, seq.patches, ADDR_A, ADDR_B, ADDR_C);
        CHECK(validate(pw, seq).ok, "%s K=%u coalesced patched check", c.model, c.K);
    }

    // coalesce_2r is Q6_K-only.
    for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_BF16, GGML_TYPE_Q8_0 }) {
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(
            dev, XdnaKernelShapeKey{ t, 64, 256, 768, 8, true, false }, seq, &err);
        CHECK(!ok && !err.empty(), "coalesce_2r rejected for %s", ggml_type_name(t));
    }
}

// 4-column partition: only 4 MemTiles exist (2 MiB), so M_macro must be <= 128
// and no instruction may reference column >= 4.
static void test_4column_partition() {
    std::printf("  4-column partition (num_cols=4, M_padded 64/128)\n");
    XdnaDeviceContext dev; // dev exposes 8 columns

    for (uint32_t M : { 64u, 128u }) {
        XdnaInstSequence seq;
        std::string      err;
        const XdnaKernelShapeKey key{ GGML_TYPE_Q4_K, M, 128, 256, 4, false, false };
        CHECK(xdna_build_or_load_sequence(dev, key, seq, &err),
              "4c M=%u N=128 K=256 build: %s", M, err.c_str());
        if (seq.words.empty()) continue;
        CHECK(seq.key.num_cols == 4, "4c M=%u key.num_cols", M);
        CHECK(fs::path(seq.xclbin_path).filename() == "xgemm_q4_k_4c.xclbin",
              "4c M=%u xclbin %s", M, seq.xclbin_path.c_str());

        // Header NumCols must be 4, and the highest touched column must be < 4.
        CHECK((seq.words[1] & 0xFF) == 4, "4c M=%u header NumCols=%u", M, seq.words[1] & 0xFF);
        const int mx = max_touched_column(seq.words);
        CHECK(mx >= 0 && mx < 4, "4c M=%u touches column %d (must be < 4)", M, mx);

        // n_groups = N / (32*4) = 1; B-patches = 1 group * 4 columns.
        size_t b_patches = 0;
        for (const auto & p : seq.patches) {
            if (p.arg_index == 1) ++b_patches;
        }
        CHECK(b_patches == 4, "4c M=%u B-patches %zu != 4", M, b_patches);

        // Static check must enforce the 4-column limit.
        const XdnaBdValidationResult vr = validate(seq.words, seq);
        CHECK(vr.ok, "4c M=%u static check: %s", M, vr.error_msg.c_str());

        // Patching with 48-bit addresses and validating still works.
        std::vector<uint32_t> pw = seq.words;
        xdna_patch_sequence_addresses(pw, seq.patches, ADDR_A, ADDR_B, ADDR_C);
        CHECK(validate(pw, seq).ok, "4c M=%u patched check", M);
    }

    // M_padded > 128 exceeds the 4-column MemTile SRAM budget.
    {
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(
            dev, XdnaKernelShapeKey{ GGML_TYPE_Q4_K, 192, 128, 256, 4, false, false }, seq, &err);
        CHECK(!ok, "4c rejects M_padded=192 (> 128)");
    }

    // A device exposing only 4 columns cannot service an 8-column key.
    {
        XdnaDeviceContext dev4;
        dev4.num_cols = 4;
        XdnaInstSequence seq;
        std::string      err;
        const bool ok = xdna_build_or_load_sequence(
            dev4, XdnaKernelShapeKey{ GGML_TYPE_Q4_K, 64, 256, 256, 8, false, false }, seq, &err);
        CHECK(!ok && !err.empty(), "4-col device rejects an 8-col key");
    }
}

// accumulate_c is a K1.5 APR outer-K flag. Keys differing only in accumulate_c
// must not collide in the T1 cache, and each must roundtrip independently.
static void test_accumulate_c_cache_isolation(const fs::path & cache, const fs::path & xclbin) {
    std::printf("  accumulate_c APR roundtrip & cache-key isolation\n");
    setup_env(cache.string(), xclbin.string());
    fs::create_directories(cache);

    XdnaDeviceContext dev;
    const ggml_type  t   = GGML_TYPE_Q4_K;
    const uint32_t   M   = 64;
    const uint32_t   N   = 256;
    const uint32_t   K   = 4096; // one full APR chunk boundary

    auto artifact = [&](bool acc) {
        return cache / ("xgemm_q4_k_m" + std::to_string(M) + "_n" + std::to_string(N) + "_k" +
                        std::to_string(K) + (acc ? "_acc" : "") + ".bin");
    };

    XdnaInstSequence s_noacc, s_acc;
    std::string      err;
    CHECK(xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ t, M, N, K, 8, false, false }, s_noacc, &err),
          "noacc build: %s", err.c_str());
    CHECK(xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ t, M, N, K, 8, false, true }, s_acc, &err),
          "acc build: %s", err.c_str());
    if (s_noacc.words.empty() || s_acc.words.empty()) return;

    CHECK(s_noacc.key.accumulate_c == false, "noacc key flag");
    CHECK(s_acc.key.accumulate_c == true, "acc key flag");

    // Cache files must be distinct (the `_acc` stem suffix isolates the key).
    CHECK(artifact(false) != artifact(true), "acc/noacc cache filenames differ");
    CHECK(fs::exists(artifact(false)), "noacc cache file persisted: %s", artifact(false).c_str());
    CHECK(fs::exists(artifact(true)), "acc cache file persisted: %s", artifact(true).c_str());

    // Both streams must independently pass the static checker.
    CHECK(validate(s_noacc.words, s_noacc).ok, "noacc stream validates");
    CHECK(validate(s_acc.words, s_acc).ok, "acc stream validates");

    // Roundtrip: reloading each key returns that key's own stream and nothing else.
    XdnaInstSequence r_noacc, r_acc;
    CHECK(xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ t, M, N, K, 8, false, false }, r_noacc, &err),
          "noacc reload: %s", err.c_str());
    CHECK(xdna_build_or_load_sequence(dev, XdnaKernelShapeKey{ t, M, N, K, 8, false, true }, r_acc, &err),
          "acc reload: %s", err.c_str());
    CHECK(r_noacc.words == s_noacc.words, "noacc cache roundtrip stable");
    CHECK(r_acc.words == s_acc.words, "acc cache roundtrip stable");
    CHECK(r_noacc.key.accumulate_c == false && r_acc.key.accumulate_c == true,
          "reloaded keys keep their accumulate_c flag");

    // The .seqmeta must record the flag, and a mismatched meta must be rejected.
    {
        const fs::path meta = cache / "xgemm_q4_k_m64_n256_k4096_acc.seqmeta";
        CHECK(fs::exists(meta), "acc .seqmeta persisted");
        std::ifstream f(meta);
        std::string   contents((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK(contains(contents, "accumulate_c 1"), "acc .seqmeta records accumulate_c 1");
        std::ifstream f2(cache / "xgemm_q4_k_m64_n256_k4096.seqmeta");
        std::string   c2((std::istreambuf_iterator<char>(f2)), std::istreambuf_iterator<char>());
        CHECK(contains(c2, "accumulate_c 0"), "noacc .seqmeta records accumulate_c 0");
    }

    // K > 4096 split into multiple APR chunks: each chunk builds its own key.
    for (uint32_t klen : { 4096u, 1024u }) {
        XdnaInstSequence s;
        std::string      e;
        const bool acc = (klen != 4096u) || (klen == 1024u);
        CHECK(xdna_build_or_load_sequence(
                  dev, XdnaKernelShapeKey{ t, 64, 256, klen, 8, false, acc }, s, &e),
              "APR chunk K=%u acc=%d build: %s", klen, (int) acc, e.c_str());
    }
}

// ---------------------------------------------------------------------------
// mlir-aie 1.4.5 transaction format (XAie_TxnHeader v0.1, header word 0x06040100)
//
//   OP_WRITE      (0)   6 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Size(=24)
//   OP_BLOCKWRITE (1)   4 words + payload : hdr, pad, RegOff, Size, data...
//   OP_MASKWRITE  (3)   7 words : hdr, pad, RegOff.lo, RegOff.hi, Value, Mask, Size(=28)
//   OP_MASKPOLL   (4)   7 words : same layout as MASKWRITE (a read/poll)
//   OP_NOOP       (5)   1 word
//   OP_TCT        (128) 4 words : hdr, Size(=16), dir | row<<8 | col<<16,
//                                 row_num<<8 | col_num<<16 | channel<<24
//   OP_DDR_PATCH  (129) 12 words: hdr, Size(=48), 4 reserved, RegAddr(u64),
//                                 ArgIdx(u64), ArgPlus(u64)
//
// v0.1 streams carry no lock ops and no host address patch points: the firmware
// binds each ShimDMA BD address from the XRT kernel argument BOs, recorded by
// OP_DDR_PATCH. The validator therefore reports mm2s_arg_mask / s2mm_arg_mask /
// arg_extent[] so callers can pin which argument every BD actually touches.
// ---------------------------------------------------------------------------
namespace v01 {
constexpr uint32_t HDR_W0           = 0x06040100u; // major 0, minor 1, DevGen 4 (AIE2P), NumRows 6
constexpr uint32_t OP_WRITE         = 0;
constexpr uint32_t OP_BLOCKWRITE    = 1;
constexpr uint32_t OP_MASKWRITE     = 3;
constexpr uint32_t OP_MASKPOLL      = 4;
constexpr uint32_t OP_NOOP          = 5;
constexpr uint32_t OP_TCT           = 128;
constexpr uint32_t OP_DDR_PATCH     = 129;
constexpr uint32_t BLOCK_HDR_WORDS  = 4; // hdr, pad, RegOff, Size
constexpr uint32_t WRITE_WORDS      = 6;
constexpr uint32_t MASK_WORDS       = 7;
constexpr uint32_t NOOP_WORDS       = 1;
constexpr uint32_t TCT_WORDS        = 4;
constexpr uint32_t PATCH_WORDS      = 12;
constexpr uint32_t BD_BASE          = 0x1D000;
constexpr uint32_t BD_STRIDE        = 0x20;
constexpr uint32_t Q_S2MM_0         = 0x1D204;
constexpr uint32_t Q_MM2S_0         = 0x1D214;
constexpr uint32_t BD_VALID         = 1u << 25;
constexpr uint32_t Q_TOKEN          = 1u << 31;
constexpr uint32_t NUM_COLS         = 8;

// Synthetic fixture buffer sizes (A = arg 0, B = arg 1, C = arg 2).
constexpr size_t EA = 2048; // A read: 512 words
constexpr size_t EB = 1024; // B read: 256 words at offset 2048
constexpr size_t EC = 4096; // C write: 1024 words
} // namespace v01

struct V01Stream {
    std::vector<uint32_t> w = { 0, 0, 0, 0 };
    uint32_t              ops = 0;

    void blockwrite(uint32_t col, uint32_t reg, const uint32_t * payload, uint32_t n) {
        w.push_back(v01::OP_BLOCKWRITE | (col << 8));
        w.push_back(0); // pad
        w.push_back(reg);
        w.push_back((v01::BLOCK_HDR_WORDS + n) * 4);
        w.insert(w.end(), payload, payload + n);
        ++ops;
    }
    void write32(uint32_t col, uint32_t reg, uint32_t value) {
        w.insert(w.end(), { v01::OP_WRITE | (col << 8), 0u, reg, 0u, value, v01::WRITE_WORDS * 4 });
        ++ops;
    }
    void maskwrite(uint32_t col, uint32_t reg, uint32_t value, uint32_t mask) {
        w.insert(w.end(), { v01::OP_MASKWRITE | (col << 8), 0u, reg, 0u, value, mask, v01::MASK_WORDS * 4 });
        ++ops;
    }
    void maskpoll(uint32_t col, uint32_t reg, uint32_t value, uint32_t mask) {
        w.insert(w.end(), { v01::OP_MASKPOLL | (col << 8), 0u, reg, 0u, value, mask, v01::MASK_WORDS * 4 });
        ++ops;
    }
    void noop() {
        w.push_back(v01::OP_NOOP);
        ++ops;
    }
    void tct(uint32_t col, uint32_t dir, uint32_t chan) {
        const uint32_t p0 = dir | (0u << 8) | (col << 16);
        const uint32_t p1 = (1u << 8) | (1u << 16) | (chan << 24);
        w.insert(w.end(), { v01::OP_TCT | (col << 8), v01::TCT_WORDS * 4, p0, p1 });
        ++ops;
    }
    void ddr_patch(uint32_t col, uint64_t reg, uint64_t arg, uint64_t plus) {
        w.push_back(v01::OP_DDR_PATCH | (col << 8));
        w.push_back(v01::PATCH_WORDS * 4);
        w.insert(w.end(), 4, 0u); // reserved
        w.push_back(uint32_t(reg & 0xFFFFFFFFu));
        w.push_back(uint32_t(reg >> 32));
        w.push_back(uint32_t(arg & 0xFFFFFFFFu));
        w.push_back(uint32_t(arg >> 32));
        w.push_back(uint32_t(plus & 0xFFFFFFFFull));
        w.push_back(uint32_t(plus >> 32));
        ++ops;
    }
    void finish(uint32_t cols = v01::NUM_COLS) {
        w[0] = v01::HDR_W0;
        w[1] = cols | (1u << 8);
        w[2] = ops;
        w[3] = uint32_t(w.size() * 4);
    }
};

struct V01Op {
    size_t   off;
    uint32_t op;
    size_t   len;
};

static bool walk_v01(const std::vector<uint32_t> & w, std::vector<V01Op> & ops) {
    ops.clear();
    if (w.size() < 4) return false;
    size_t off = 4;
    for (uint32_t i = 0; i < w[2]; ++i) {
        if (off >= w.size()) return false;
        const uint32_t op = w[off] & 0xFF;
        size_t         len;
        switch (op) {
        case v01::OP_WRITE: len = v01::WRITE_WORDS; break;
        case v01::OP_BLOCKWRITE:
            if (off + 3 >= w.size()) return false;
            len = w[off + 3] / 4;
            break;
        case v01::OP_MASKWRITE: len = v01::MASK_WORDS; break;
        case v01::OP_TCT: len = v01::TCT_WORDS; break;
        case v01::OP_DDR_PATCH: len = v01::PATCH_WORDS; break;
        default: return false;
        }
        if (len == 0) return false;
        ops.push_back({ off, op, len });
        off += len;
    }
    return off == w[3] / 4 && off == w.size();
}

static const V01Op * find_v01_op(const std::vector<V01Op> & ops, uint32_t op, int nth = 0) {
    for (const V01Op & o : ops) {
        if (o.op == op && nth-- == 0) return &o;
    }
    return nullptr;
}

// Valid v0.1 stream: A(2048 B, arg 0) + B(1024 B, arg 1 @ +2048) read over MM2S,
// C(4096 B, arg 2) written over S2MM. A and C tasks issue tokens and are retired
// by OP_TCT; B is a non-token task, as real IRON bundles emit.
static std::vector<uint32_t> make_v01_good(bool with_poll = false) {
    V01Stream s;
    const uint32_t a_payload[8] = { 512, 0, 0, 64, 64, 64, 1, v01::BD_VALID };
    const uint32_t b_payload[8] = { 256, 0, 0, 32, 32, 32, 1, v01::BD_VALID };
    const uint32_t c_payload[8] = { 1024, 0, 0, 64, 64, 64, 1, v01::BD_VALID };

    s.blockwrite(0, v01::BD_BASE + 0 * v01::BD_STRIDE, a_payload, 8);
    s.ddr_patch(0, v01::BD_BASE + 0 * v01::BD_STRIDE + 4, 0, 0);
    s.blockwrite(0, v01::BD_BASE + 1 * v01::BD_STRIDE, b_payload, 8);
    s.ddr_patch(0, v01::BD_BASE + 1 * v01::BD_STRIDE + 4, 1, 2048);
    s.blockwrite(0, v01::BD_BASE + 2 * v01::BD_STRIDE, c_payload, 8);
    s.ddr_patch(0, v01::BD_BASE + 2 * v01::BD_STRIDE + 4, 2, 0);
    // Shim register outside the BD window / task queues: exercises OP_MASKWRITE.
    s.maskwrite(0, 0x1D200, 0x00000F00, 0x00001F00);
    s.write32(0, v01::Q_MM2S_0, v01::Q_TOKEN | 0); // A token
    s.tct(0, 1, 0);                                  // await MM2S0 on col 0
    s.write32(0, v01::Q_MM2S_0, 1);                  // B, no token
    s.write32(0, v01::Q_S2MM_0, v01::Q_TOKEN | 2);   // C token
    s.tct(0, 0, 0);                                  // await S2MM0 on col 0
    if (with_poll) {
        // A status poll is a read: it must not count as a write on the register.
        // Same shape as the real q6k 27b bundle: MM2S_0 status, mask bit 22, value 0.
        s.maskpoll(0, 0x1D228, 0u, 0x00400000u);
        s.noop();
    }
    s.finish();
    return s.w;
}

static XdnaBdValidationResult validate_v01(const std::vector<uint32_t> & w, size_t ea = v01::EA,
                                           size_t eb = v01::EB, size_t ec = v01::EC) {
    return xdna_validate_inst_stream(w.data(), w.size(), ea, eb, ec);
}

static bool read_u32_words(const fs::path & p, std::vector<uint32_t> & out) {
    std::error_code ec;
    const uintmax_t sz = fs::file_size(p, ec);
    if (ec || sz == 0 || sz % 4 != 0) return false;
    std::ifstream f(p, std::ios::binary);
    if (!f) return false;
    out.resize(size_t(sz / 4));
    f.read(reinterpret_cast<char *>(out.data()), std::streamsize(sz));
    return bool(f) && f.gcount() == std::streamsize(sz);
}

static void test_v01_synthetic_valid() {
    std::printf("  v0.1 synthetic stream (mlir-aie 1.4.5 header 0x06040100)\n");
    const std::vector<uint32_t> good = make_v01_good();
    CHECK(good[0] == v01::HDR_W0, "fixture header 0x%08x", good[0]);
    CHECK(good[3] == good.size() * 4, "fixture TxnSize %u != %zu words", good[3], good.size());
    CHECK((good[1] & 0xFF) == 8, "fixture NumCols %u", good[1] & 0xFF);

    std::vector<V01Op> ops;
    CHECK(walk_v01(good, ops), "v0.1 fixture walker");
    CHECK(ops.size() == good[2], "walked %zu ops != NumOps %u", ops.size(), good[2]);

    const XdnaBdValidationResult r = validate_v01(good);
    CHECK(r.ok, "valid v0.1 stream rejected: %s", r.error_msg.c_str());
    CHECK(r.v01, "v0.1 stream not flagged v01");
    CHECK(r.mm2s_arg_mask == 0x3, "mm2s_arg_mask 0x%x != 0x3", unsigned(r.mm2s_arg_mask));
    CHECK(r.s2mm_arg_mask == 0x4, "s2mm_arg_mask 0x%x != 0x4", unsigned(r.s2mm_arg_mask));
    CHECK(r.arg_extent[0] == v01::EA, "arg_extent[0] %zu != %zu", r.arg_extent[0], v01::EA);
    CHECK(r.arg_extent[1] == 3072, "arg_extent[1] %zu != 3072", r.arg_extent[1]);
    CHECK(r.arg_extent[2] == v01::EC, "arg_extent[2] %zu != %zu", r.arg_extent[2], v01::EC);
    CHECK(r.shim_s2mm_bytes == v01::EC, "shim_s2mm_bytes %zu != %zu", r.shim_s2mm_bytes, v01::EC);
    CHECK(r.shim_mm2s_bytes == v01::EA + v01::EB, "shim_mm2s_bytes %zu != %zu", r.shim_mm2s_bytes,
          v01::EA + v01::EB);
    CHECK(r.bd_count == 3, "bd_count %u != 3", r.bd_count);
    std::printf("  v0.1 masks mm2s=0x%x s2mm=0x%x ext=[%zu,%zu,%zu] bds=%u\n", unsigned(r.mm2s_arg_mask),
                unsigned(r.s2mm_arg_mask), r.arg_extent[0], r.arg_extent[1], r.arg_extent[2], r.bd_count);

    // Exact-byte-size contract: C must equal ec, A/B are lower bounds.
    CHECK(!validate_v01(good, v01::EA, v01::EB, v01::EC - 4).ok, "C byte total short accepted");
    CHECK(!validate_v01(good, v01::EA, v01::EB, v01::EC + 4096).ok, "C byte total long accepted");
    CHECK(!validate_v01(good, v01::EA + 4, v01::EB, v01::EC).ok, "A lower bound violated accepted");
    CHECK(!validate_v01(good, v01::EA, v01::EB + 4, v01::EC).ok, "B lower bound violated accepted");

    // A v0.1 stream whose header is v1.0 must take the v1.0 validator path.
    std::vector<uint32_t> v1 = good;
    v1[0] = 0x00040001u | (6u << 24); // major 1, minor 0 -> not v0.1
    const XdnaBdValidationResult rv1 = validate_v01(v1);
    CHECK(!rv1.v01, "v1.0 header misdetected as v0.1");
}

// A MASKPOLL (opcode 4) is a read/poll with the MASKWRITE layout. The v0.1
// validator must accept it (it was falling through to the unknown-opcode
// branch and rejecting real 27b T1 bundles) without treating it as a register
// write, and must still enforce its Size word and column bound.
static void test_v01_maskpoll() {
    std::printf("  v0.1 MASKPOLL op\n");
    const std::vector<uint32_t> good = make_v01_good(true);
    CHECK(good[0] == v01::HDR_W0, "poll fixture header 0x%08x", good[0]);
    CHECK(good[3] == good.size() * 4, "poll fixture TxnSize %u != %zu words", good[3], good.size());

    const size_t poll_off = good.size() - v01::MASK_WORDS - v01::NOOP_WORDS; // poll, then NOOP, then finish()
    CHECK(good.back() == v01::OP_NOOP, "fixture tail is not NOOP: 0x%08x", good.back());
    CHECK((good[poll_off] & 0xFFu) == v01::OP_MASKPOLL, "fixture tail opcode %u != MASKPOLL",
          good[poll_off] & 0xFFu);

    // A v0.1 stream containing one MASKPOLL validates OK.
    const XdnaBdValidationResult r = validate_v01(good);
    CHECK(r.ok, "MASKPOLL stream rejected: %s", r.error_msg.c_str());
    CHECK(r.v01, "MASKPOLL stream not flagged v01");

    // A MASKPOLL whose Size word is not 28 is corrupt.
    {
        std::vector<uint32_t> w = good;
        w[poll_off + 6] = v01::MASK_WORDS * 4 - 4; // 24
        const XdnaBdValidationResult rb = validate_v01(w);
        CHECK(!rb.ok && contains(rb.error_msg, "corrupt MASKPOLL"), "MASKPOLL Size=24 accepted: %s",
              rb.error_msg.c_str());
        std::printf("  gate v0.1 MASKPOLL Size=24 -> %s\n", rb.error_msg.c_str());
    }

    // Polls on write-only targets (BD config word, task queue) or on a non-shim row are rejected.
    {
        const uint32_t bad_regs[] = { v01::BD_BASE, v01::Q_MM2S_0, (1u << 20) | 0x1D228u, 0x1D230u };
        for (uint32_t reg : bad_regs) {
            std::vector<uint32_t> w = good;
            w[poll_off + 2] = reg;
            const XdnaBdValidationResult rr = validate_v01(w);
            CHECK(!rr.ok && contains(rr.error_msg, "not a ShimDMA channel status register"),
                  "MASKPOLL reg 0x%x accepted: %s", reg, rr.error_msg.c_str());
        }
        std::printf("  gate v0.1 MASKPOLL on BD/queue/non-shim register -> rejected\n");
    }

    // An impossible condition (value bits outside mask) is rejected.
    {
        std::vector<uint32_t> w = good;
        w[poll_off + 4] = 0x1u; // mask is 0x00400000
        const XdnaBdValidationResult ri = validate_v01(w);
        CHECK(!ri.ok && contains(ri.error_msg, "can never match"), "impossible MASKPOLL accepted: %s",
              ri.error_msg.c_str());
        std::printf("  gate v0.1 MASKPOLL impossible -> %s\n", ri.error_msg.c_str());
    }

    // A MASKPOLL targeting column >= NumCols is rejected.
    {
        std::vector<uint32_t> w = good;
        w[poll_off + 2] = 9u << 25; // RegOff column 9 >= NumCols (8)
        w[poll_off + 3] = 0;
        const XdnaBdValidationResult rc = validate_v01(w);
        CHECK(!rc.ok && contains(rc.error_msg, "MASKPOLL targets column index 9"), "MASKPOLL col 9 accepted: %s",
              rc.error_msg.c_str());
        std::printf("  gate v0.1 MASKPOLL col 9 -> %s\n", rc.error_msg.c_str());
    }
}

// Golden read-only check against the real mlir-aie 1.4.5 bundles in the kernel
// cache. The 256x256x256 streams are skipped gracefully when the cache is absent
// so the suite stays portable.
static void test_v01_cache_golden() {
    const char * home = std::getenv("HOME");
    if (!home) {
        std::printf("  (skip v0.1 golden: HOME unset)\n");
        return;
    }
    const fs::path kdir = fs::path(home) / ".cache" / "ggml-xdna" / "kernels";
    struct Golden {
        const char * file;
        size_t       eb; // 256^3 B bytes for this weight dtype
    };
    // M = N = K = 256. A = 256*256*2, C = 256*256*4. B = row_bytes * 256.
    const Golden cases[] = {
        { "xgemm_q4k.insts.bin", 36864 },   // (256/256)*144 B row
        { "xgemm_bf16.insts.bin", 131072 }, // 2 B * 256 row
    };
    const size_t ea = size_t(256) * 256 * 2;
    const size_t ec = size_t(256) * 256 * 4;

    for (const Golden & g : cases) {
        const fs::path p = kdir / g.file;
        std::vector<uint32_t> w;
        if (!read_u32_words(p, w)) {
            std::printf("  (skip v0.1 golden %s: not present)\n", g.file);
            continue;
        }
        const XdnaBdValidationResult r = xdna_validate_inst_stream(w.data(), w.size(), ea, g.eb, ec);
        CHECK(r.ok, "golden %s rejected: %s", g.file, r.error_msg.c_str());
        CHECK(r.v01, "golden %s not detected as v0.1", g.file);
        CHECK(r.mm2s_arg_mask == 0x3, "golden %s mm2s_arg_mask 0x%x", g.file, unsigned(r.mm2s_arg_mask));
        CHECK(r.s2mm_arg_mask == 0x4, "golden %s s2mm_arg_mask 0x%x", g.file, unsigned(r.s2mm_arg_mask));
        if (r.ok) {
            std::printf("  golden %s: %zu words, ext=[%zu,%zu,%zu], %u BDs\n", g.file, w.size(),
                        r.arg_extent[0], r.arg_extent[1], r.arg_extent[2], r.bd_count);
        }
    }
}

static void test_v01_negative() {
    std::printf("  v0.1 negative streams\n");
    const std::vector<uint32_t> good = make_v01_good();
    std::vector<V01Op>         ops;
    CHECK(walk_v01(good, ops), "walker");
    const V01Op * bw  = find_v01_op(ops, v01::OP_BLOCKWRITE, 0);
    const V01Op * pa  = find_v01_op(ops, v01::OP_DDR_PATCH, 0); // A patch
    const V01Op * pb  = find_v01_op(ops, v01::OP_DDR_PATCH, 1); // B patch
    const V01Op * pc  = find_v01_op(ops, v01::OP_DDR_PATCH, 2); // C patch
    CHECK(bw && pa && pb && pc, "fixture ops missing");

    // (1) Truncated header / TxnSize mismatch.
    {
        XdnaBdValidationResult r = xdna_validate_inst_stream(good.data(), 3, v01::EA, v01::EB, v01::EC);
        CHECK(!r.ok && contains(r.error_msg, "truncated"), "(1) short header: %s", r.error_msg.c_str());

        std::vector<uint32_t> w = good;
        w[3] += 4;
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "header"), "(1) TxnSize mismatch: %s", r.error_msg.c_str());

        w = good;
        w.pop_back(); // stream shorter than the declared TxnSize
        r = validate_v01(w);
        CHECK(!r.ok, "(1) truncated tail accepted");

        r = xdna_validate_inst_stream(nullptr, 0, v01::EA, v01::EB, v01::EC);
        CHECK(!r.ok && !r.error_msg.empty(), "(1) null stream accepted");
        std::printf("  gate v0.1 (1) truncated header -> %s\n", r.error_msg.c_str());
    }
    // (2) Truncated 4-word BLOCKWRITE packet / bad Size word.
    {
        std::vector<uint32_t> t(good.begin(), good.begin() + std::ptrdiff_t(bw->off + v01::BLOCK_HDR_WORDS));
        t[2] = 1;
        t[3] = uint32_t(t.size() * 4);
        XdnaBdValidationResult r = validate_v01(t);
        CHECK(!r.ok && contains(r.error_msg, "truncated packet"), "(2) truncated packet: %s", r.error_msg.c_str());
        std::printf("  gate v0.1 (2) truncated BLOCKWRITE -> %s\n", r.error_msg.c_str());

        std::vector<uint32_t> w = good;
        w[bw->off + 3] = 0x7FFFFFFCu; // oversized Size word
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "truncated"), "(2) oversized Size: %s", r.error_msg.c_str());

        w[bw->off + 3] = v01::BLOCK_HDR_WORDS * 4; // Size == bare header, no payload
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "BLOCKWRITE"), "(2) empty payload: %s", r.error_msg.c_str());

        w[bw->off + 3] = 0; // not word aligned / zero
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "BLOCKWRITE"), "(2) Size 0: %s", r.error_msg.c_str());
    }
    // (3) Argument binding: read from arg 2, out-of-range arg, wrong s2mm mask.
    {
        // A patched to arg 2 -> read_bytes[0] stays 0 < ea.
        std::vector<uint32_t> w = good;
        w[pa->off + 8] = 2;
        w[pa->off + 9] = 0;
        XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "MM2S byte total"), "(3) A read from arg 2: %s", r.error_msg.c_str());
        CHECK(r.mm2s_arg_mask == 0x6, "(3) A->arg2 + B->arg1 mask 0x%x", unsigned(r.mm2s_arg_mask));

        // B patched to arg 2 -> read_bytes[1] stays 0 < eb.
        w = good;
        w[pb->off + 8] = 2;
        w[pb->off + 9] = 0;
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "MM2S byte total"), "(3) B read from arg 2: %s", r.error_msg.c_str());

        // arg index >= 3 is rejected outright.
        w = good;
        w[pc->off + 8] = 3;
        w[pc->off + 9] = 0;
        r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "out of range"), "(3) arg 3: %s", r.error_msg.c_str());

        // A C write bound to arg 0/1 is surfaced through s2mm_arg_mask: the
        // validator bounds every device write by the C size whichever argument
        // receives it, and the caller must pin the mask.
        w = good;
        w[pc->off + 8] = 0;
        w[pc->off + 9] = 0;
        r = validate_v01(w);
        CHECK(r.s2mm_arg_mask == 0x1, "(3) C->arg0 s2mm mask 0x%x (expected surfaced as 0x1)",
              unsigned(r.s2mm_arg_mask));
        CHECK(r.s2mm_arg_mask != 0x4, "(3) wrong s2mm arg not surfaced");

        w = good;
        w[pc->off + 8] = 1;
        w[pc->off + 9] = 0;
        r = validate_v01(w);
        CHECK(r.s2mm_arg_mask == 0x2, "(3) C->arg1 s2mm mask 0x%x", unsigned(r.s2mm_arg_mask));
        std::printf("  gate v0.1 (3) arg bindings -> masks mm2s=0x%x s2mm=0x%x\n",
                    unsigned(r.mm2s_arg_mask), unsigned(r.s2mm_arg_mask));
    }
    // (4) Unpatched queued BD: a raw address-word write discards the host binding.
    {
        std::vector<uint32_t> w = good;
        const size_t at = pa->off + pa->len;
        const uint32_t wipe[6] = { v01::OP_WRITE, 0u, v01::BD_BASE + 4, 0u, 0u, v01::WRITE_WORDS * 4 };
        w.insert(w.begin() + std::ptrdiff_t(at), wipe, wipe + 6);
        w[2] += 1;
        w[3] = uint32_t(w.size() * 4);
        const XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "without a host address patch"), "(4) unpatched BD: %s",
              r.error_msg.c_str());
        std::printf("  gate v0.1 (4) unpatched BD -> %s\n", r.error_msg.c_str());
    }
    // (5) BD extent overflowing the buffer size rounded up to 4 KiB.
    {
        std::vector<uint32_t> w = good;
        // B: eb = 1024 -> limit 4096; offset 3520 + 1024 B leaves the buffer.
        w[pb->off + 10] = 3520;
        w[pb->off + 11] = 0;
        XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "leaves argument"), "(5) B extent overflow: %s", r.error_msg.c_str());
        std::printf("  gate v0.1 (5) BD extent overflow -> %s\n", r.error_msg.c_str());

        // A: ea = 2048 -> limit 4096; offset 4096 is already outside the BO window.
        w = good;
        w[pa->off + 10] = 4096;
        w[pa->off + 11] = 0;
        r = validate_v01(w);
        CHECK(!r.ok, "(5) A offset at limit accepted");
    }
    // (6) Trailing garbage / NumOps mismatch.
    {
        std::vector<uint32_t> w = good;
        w.push_back(5u);
        w[3] += 4;
        XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "trailing"), "(6) trailing word: %s", r.error_msg.c_str());
        std::printf("  gate v0.1 (6) trailing garbage -> %s\n", r.error_msg.c_str());

        w = good;
        w[2] += 1; // claims one op too many
        r = validate_v01(w);
        CHECK(!r.ok, "(6) NumOps too high accepted");

        w = good;
        w[2] -= 1; // leaves the last op unparsed
        r = validate_v01(w);
        CHECK(!r.ok, "(6) NumOps too low accepted");
    }
    // (7) Unsupported opcode in a v0.1 stream.
    {
        std::vector<uint32_t> w = good;
        w[ops[0].off] = (w[ops[0].off] & ~0xFFu) | 0x02u; // BLOCKSET (2) is not implemented
        const XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "unknown transaction opcode"), "(7) bad opcode: %s",
              r.error_msg.c_str());
        std::printf("  gate v0.1 (7) unsupported opcode -> %s\n", r.error_msg.c_str());

        // Custom opcode >=128 that v0.1 does not implement.
        w = good;
        w[ops[0].off] = (w[ops[0].off] & ~0xFFu) | 130u;
        CHECK(!validate_v01(w).ok, "(7) opcode 130 accepted");
    }
    // (8) DDR_PATCH targeting something that is not a ShimDMA BD address word.
    {
        std::vector<uint32_t> w = good;
        w[pa->off + 6] = v01::BD_BASE + 8; // length word of BD0, not the address word
        w[pa->off + 7] = 0;
        const XdnaBdValidationResult r = validate_v01(w);
        CHECK(!r.ok && contains(r.error_msg, "not a ShimDMA BD address word"), "(8) bad patch reg: %s",
              r.error_msg.c_str());
        std::printf("  gate v0.1 (8) bad DDR_PATCH register -> %s\n", r.error_msg.c_str());
    }
}

static void test_fuzz() {
    XdnaDeviceContext        dev;
    const XdnaKernelShapeKey key{ GGML_TYPE_Q4_0, 64, 512, 256 };
    XdnaInstSequence         seq;
    std::string              err;
    CHECK(xdna_build_or_load_sequence(dev, key, seq, &err), "build: %s", err.c_str());
    if (seq.words.empty()) return;
    std::mt19937_64 rng(0xC0FFEEull);
    size_t          rejected = 0;
    const int       iters    = 10000;
    for (int it = 0; it < iters; ++it) {
        std::vector<uint32_t> w = seq.words;
        const int nmut = 1 + int(rng() % 4);
        for (int m = 0; m < nmut; ++m) {
            const size_t i = rng() % w.size();
            switch (rng() % 4) {
            case 0: w[i] ^= 1u << (rng() % 32); break;
            case 1: w[i] = uint32_t(rng()); break;
            case 2: w[i] = 0; break;
            default: w.resize(std::max<size_t>(1, rng() % w.size())); break;
            }
        }
        const size_t n = rng() % 8 == 0 ? rng() % (w.size() + 1) : w.size();
        auto r = xdna_validate_inst_stream(w.data(), n, seq.expected_a_bytes, seq.expected_b_bytes, seq.expected_c_bytes);
        if (!r.ok) {
            ++rejected;
            CHECK(!r.error_msg.empty(), "rejection without message");
        }
        // patcher must never write out of bounds
        std::vector<XdnaInstPatchPoint> pp = seq.patches;
        pp[rng() % pp.size()].word_offset_lo = uint32_t(rng());
        xdna_patch_sequence_addresses(w, pp, ADDR_A, ADDR_B, ADDR_C);
    }
    std::printf("  fuzz: %d mutated streams, %zu rejected, no crash\n", iters, rejected);
    CHECK(rejected > iters / 2, "fuzzing rejected too few corrupt streams (%zu)", rejected);
}

int main() {
    char tmpl[] = "/tmp/xdna_w1_seq_cacheXXXXXX";
    const char * root_c = mkdtemp(tmpl);
    if (!root_c) {
        std::fprintf(stderr, "mkdtemp failed\n");
        return 2;
    }
    const fs::path root(root_c);
    const fs::path cache = root / "shape_cache";
    const fs::path xcl   = root / "shape_xclbin";
    fs::create_directories(xcl);
    setup_env(cache.string(), xcl.string());

    std::printf("test_seq_validator\n");
    test_dtype_support();
    std::printf("  dtype support: done\n");

    for (ggml_type t : k_supported) {
        test_shape(t, 32, 256, 256);
        test_shape(t, 128, 512, 1024);
        test_shape(t, 64, 768, 512);
        test_shape(t, 320, 1024, 2048);
        // second pass hits the T1 cache populated by the first
        test_shape(t, 128, 512, 1024);
    }
    std::printf("  7 dtypes x shapes (T2 + T1 reload, patch, validate): done\n");

    test_patch_flags_and_bounds();
    test_invalid_keys();
    std::printf("  patch flags / invalid keys: done\n");

    test_t1_cache_roundtrip(root / "roundtrip", cache, xcl);
    std::printf("  T1 cache roundtrip: done\n");

    test_negative_gates();
    std::printf("  negative R-9 gates (a)-(e) + extras: done\n");

    // R-5 Wave 2 geometry / coalescing / partition / APR-flag coverage.
    test_q6k_n_core_16();
    test_q6k_coalesce_2r();
    test_4column_partition();
    test_accumulate_c_cache_isolation(root / "acc_cache", xcl);
    setup_env(cache.string(), xcl.string());
    std::printf("  R-5 Wave 2 Q6_K / 4c / accumulate_c: done\n");

    // mlir-aie 1.4.5 (XAie_TxnHeader v0.1) stream validation.
    test_v01_synthetic_valid();
    test_v01_maskpoll();
    test_v01_cache_golden();
    test_v01_negative();
    std::printf("  mlir-aie v0.1 stream validation: done\n");

    test_fuzz();

    std::error_code ec;
    fs::remove_all(root, ec);

    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("ALL TESTS PASSED\n");
    return g_failures == 0 ? 0 : 1;
}
