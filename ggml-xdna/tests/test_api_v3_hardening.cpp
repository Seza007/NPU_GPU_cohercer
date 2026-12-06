// ggml-xdna — CTest suite: test_api_v3_hardening
//
// Unit tests for the GGML_BACKEND_API_VERSION 2/3 hardening checks (all host-only,
// requiring zero NPU kernel execution):
//
//   1. Zero-size buffer & allocation safety:
//      - ggml_backend_buft_alloc_buffer(buft, 0) and direct buft->iface.alloc_buffer(buft, 0)
//      - zero allocated_bytes growth, null get_base without assert, clear/free/sync safety
//   2. API v3 multi_buffer / alloc_buffer_n / set_tensor_n safety:
//      - >2 GiB get_alloc_size_n planning over XDNA_SOFT_MAX_BUF_BYTES without RAM alloc
//      - multi_buffer wrapping multiple XDNA_Host sub-buffers: get_base == nullptr (no assert),
//        set_usage propagation, ggml_backend_tensor_set_n / get_n across sub-buffers, and
//        per-sub-buffer weights_dirty tracking
//   3. XdnaExecEngine supports/claim rejections (hardware-free):
//      - unsupported dtypes (Q8_0, NVFP4, scaled types)
//      - MUL_MAT / MUL_MAT_ID with non-null scale / input_scale / extra src[2..4]
//      - GGML_PREC_F32 on MUL_MAT / MUL_MAT_ID / FLASH_ATTN_EXT
//      - FLASH_ATTN_EXT with sinks / extra src[4..] (v3: kv_rows, indexed bias)
//   4. ggml_backend_dev_supports_op rejections in both ACCEL and IGPU modes:
//      - verifies positive controls (Q4_K) still pass and every unsafe op returns false
//   5. MUL_MAT / MUL_MAT_ID shape gate (XdnaExecEngine, default T1 config vs GGML_XDNA_ALLOW_T2),
//      including the Inkling dimensions K=1152, N=384, N=201024
//   6. graph_compute: a shape without an NPU kernel runs on the CPU and is counted as
//      cpu_fallbacks_no_bundle, while ACCEL supports_op keeps claiming it
//   7. Shape-gate bundle lookup is cached per config: a second lookup does not touch the
//      filesystem (removed bundles do not change a positive), a cached negative is re-scanned
//      once GGML_XDNA_GATE_NEG_TTL_MS expires, a config change rescans, concurrent gate calls
//      agree, and a '|' inside a cache / profile dir does not collide with another config's key;
//      a gate-accepted bundle is also found by the execute path once the gate's negative expired
//      while the execute path's negative is still fresh

#include "ggml-xdna.h"
#include "xdna_common.hpp"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#if defined(__GNUC__)
#    pragma GCC diagnostic push
#    pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "ggml-impl.h"
#if defined(__GNUC__)
#    pragma GCC diagnostic pop
#endif

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <thread>
#include <chrono>
#include <vector>

#include <unistd.h>

namespace {

int g_checks   = 0;
int g_failures = 0;

void expect(bool cond, const char * label) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "  [FAIL] %s\n", label);
    }
}

struct EnvRestore {
    const char * name;
    bool         had_val = false;
    std::string  old_val;

    explicit EnvRestore(const char * n) : name(n) {
        if (const char * v = std::getenv(name)) {
            had_val = true;
            old_val = v;
        }
    }

    ~EnvRestore() {
        if (had_val) {
            setenv(name, old_val.c_str(), 1);
        } else {
            unsetenv(name);
        }
        xdna::XdnaConfig::reload_from_env();
    }
};

ggml_context * make_ctx(size_t bytes = 16u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

// Keep one synthetic device + bufts for host-only buffer tests so we don't leak per-call.
xdna::XdnaDeviceContext & test_dev_ctx() {
    static xdna::XdnaDeviceContext ctx;
    ctx.xrt_available = false;
    return ctx;
}

ggml_backend_buffer_type_t test_host_buft() {
    static ggml_backend_device dummy_dev{};
    static ggml_backend_buffer_type_t buft = xdna::xdna_create_host_buft(&test_dev_ctx(), &dummy_dev);
    return buft;
}

ggml_backend_buffer_type_t test_excl_buft() {
    static ggml_backend_device dummy_dev{};
    static ggml_backend_buffer_type_t buft = xdna::xdna_create_excl_buft(&test_dev_ctx(), &dummy_dev);
    return buft;
}

void set_mode_env(const char * mode, const char * enable_fa = nullptr) {
    if (mode) {
        setenv("GGML_XDNA_MODE", mode, 1);
    } else {
        unsetenv("GGML_XDNA_MODE");
    }
    if (enable_fa) {
        setenv("GGML_XDNA_ENABLE_FA", enable_fa, 1);
    } else {
        unsetenv("GGML_XDNA_ENABLE_FA");
    }
    xdna::XdnaConfig::reload_from_env();
}

void test_zero_size_buffers() {
    std::fprintf(stderr, "\n[test] 1. Zero-size buffer & allocation safety\n");

    xdna::XdnaDeviceContext & dev_ctx = test_dev_ctx();
    const size_t before_bytes = dev_ctx.allocated_bytes.load();

    for (ggml_backend_buffer_type_t buft : { test_host_buft(), test_excl_buft() }) {
        expect(buft != nullptr, "buft created");
        if (!buft) {
            continue;
        }

        // Public wrapper path (ggml_backend_buft_alloc_buffer(buft, 0))
        {
            ggml_backend_buffer_t zbuf = ggml_backend_buft_alloc_buffer(buft, 0);
            expect(zbuf != nullptr, "ggml_backend_buft_alloc_buffer(buft, 0) succeeds");
            if (zbuf) {
                expect(ggml_backend_buffer_get_size(zbuf) == 0, "public zero-size buffer has size 0");
                expect(ggml_backend_buffer_get_base(zbuf) == nullptr, "public zero-size buffer base is nullptr");
                expect(dev_ctx.allocated_bytes.load() == before_bytes, "public zero-size alloc does not charge allocated_bytes");
                ggml_backend_buffer_set_usage(zbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_clear(zbuf, 0xA5);
                ggml_backend_buffer_free(zbuf);
            }
            expect(dev_ctx.allocated_bytes.load() == before_bytes, "public zero-size free leaves allocated_bytes unchanged");
        }

        // Direct iface.alloc_buffer(buft, 0) path (bypasses ggml_backend_buft_alloc_buffer shortcut)
        {
            ggml_backend_buffer_t zbuf = buft->iface.alloc_buffer(buft, 0);
            expect(zbuf != nullptr, "direct iface.alloc_buffer(buft, 0) succeeds");
            if (zbuf) {
                expect(ggml_backend_buffer_get_size(zbuf) == 0, "direct zero-size buffer has size 0");
                expect(ggml_backend_buffer_get_base(zbuf) == nullptr, "direct zero-size buffer base is nullptr");
                expect(dev_ctx.allocated_bytes.load() == before_bytes, "direct zero-size alloc allocates 0 bytes (no 4096B BO)");
                if (zbuf->iface.get_base) {
                    expect(zbuf->iface.get_base(zbuf) == nullptr, "direct iface.get_base returns nullptr on size 0");
                }
                ggml_backend_buffer_set_usage(zbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                ggml_backend_buffer_clear(zbuf, 0x5A);
                if (zbuf->iface.clear) {
                    zbuf->iface.clear(zbuf, 0x5A);
                }

                ggml_context * ctx = make_ctx();
                ggml_tensor * empty_t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 0);
                empty_t->buffer = zbuf;
                ggml_backend_tensor_set(empty_t, nullptr, 0, 0);
                ggml_backend_tensor_get(empty_t, nullptr, 0, 0);
                ggml_backend_tensor_memset(empty_t, 0, 0, 0);
                xdna::XdnaBufferContext * bctx = xdna::xdna_get_buffer_ctx(empty_t, nullptr);
                if (bctx) {
                    expect(!bctx->weights_dirty.load(), "zero-size buffer stays non-dirty");
                    expect(xdna::xdna_sync_buffer_if_dirty(bctx), "sync on zero-size buffer is safe");
                }
                empty_t->buffer = nullptr;
                ggml_free(ctx);
                ggml_backend_buffer_free(zbuf);
            }
            expect(dev_ctx.allocated_bytes.load() == before_bytes, "direct zero-size free leaves allocated_bytes unchanged");
        }
    }

    // Empty context alloc_ctx_tensors_from_buft must safely return nullptr.
    {
        ggml_context * empty_ctx = make_ctx();
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors_from_buft(empty_ctx, test_host_buft());
        expect(b == nullptr, "empty context alloc_ctx_tensors_from_buft returns nullptr");
        ggml_free(empty_ctx);
    }
}

void test_multi_buffer_and_set_tensor_n() {
    std::fprintf(stderr, "\n[test] 2. Multi-buffer (>2 GiB planning) & set_tensor_n safety\n");

    ggml_backend_buffer_type_t buft = test_host_buft();
    expect(ggml_backend_buft_get_max_size(buft) == xdna::XDNA_SOFT_MAX_BUF_BYTES,
           "XDNA_Host max_size == XDNA_SOFT_MAX_BUF_BYTES (2 GiB)");

#if GGML_BACKEND_API_VERSION >= 3
    // Verify > 2 GiB planning via ggml_backend_alloc_ctx_tensors_from_buft_size without allocating RAM.
    {
        ggml_context * ctx = make_ctx();
        // Three 900 MiB F32 tensors (~2.7 GiB total > 2 GiB max_size)
        const int64_t ne0 = 1024;
        const int64_t ne1 = 230400; // 1024 * 230400 * 4 = 900 MiB
        ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_tensor * t2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        (void) t0; (void) t1; (void) t2;
        const size_t planned = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
        expect(planned >= 3ull * 900ull * 1024ull * 1024ull,
               "v3 get_alloc_size_n plans > 2 GiB multi-chunk context cleanly");
        ggml_free(ctx);
    }

    // Verify multi_buffer get_base(nullptr), set_usage propagation, and set_tensor_n / get_tensor_n
    // across distinct XDNA_Host sub-buffers.
    {
        xdna::XdnaDeviceContext & dev_ctx = test_dev_ctx();
        const size_t before_bytes = dev_ctx.allocated_bytes.load();

        ggml_backend_buffer_t b0 = ggml_backend_buft_alloc_buffer(buft, 4096);
        ggml_backend_buffer_t b1 = ggml_backend_buft_alloc_buffer(buft, 4096);
        expect(b0 != nullptr && b1 != nullptr, "two 4 KiB XDNA_Host sub-buffers allocated");
        if (b0 && b1) {
            ggml_backend_buffer_t subs[2] = { b0, b1 };
            ggml_backend_buffer_t mbuf = ggml_backend_multi_buffer_alloc_buffer(subs, 2);
            expect(mbuf != nullptr, "multi_buffer created");
            if (mbuf) {
                expect(ggml_backend_buffer_is_multi_buffer(mbuf), "buffer is_multi_buffer == true");
                expect(ggml_backend_buffer_get_base(mbuf) == nullptr,
                       "v3 ggml_backend_buffer_get_base(multi_buffer) returns nullptr without asserting");
                ggml_backend_buffer_set_usage(mbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                expect(ggml_backend_buffer_get_usage(b0) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                       ggml_backend_buffer_get_usage(b1) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
                       "set_usage propagates through multi_buffer to all sub-buffers");

                ggml_context * ctx = make_ctx();
                ggml_tensor * t0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                ggml_tensor * t1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                expect(ggml_backend_tensor_alloc(b0, t0, ggml_backend_buffer_get_base(b0)) == GGML_STATUS_SUCCESS,
                       "t0 allocated in sub-buffer 0");
                expect(ggml_backend_tensor_alloc(b1, t1, ggml_backend_buffer_get_base(b1)) == GGML_STATUS_SUCCESS,
                       "t1 allocated in sub-buffer 1");

                xdna::XdnaBufferContext * bctx0 = xdna::xdna_get_buffer_ctx(t0, nullptr);
                xdna::XdnaBufferContext * bctx1 = xdna::xdna_get_buffer_ctx(t1, nullptr);
                expect(bctx0 != nullptr && bctx1 != nullptr && bctx0 != bctx1,
                       "sub-buffers have distinct XdnaBufferContexts");
                if (bctx0 && bctx1) {
                    bctx0->weights_dirty.store(false, std::memory_order_release);
                    bctx1->weights_dirty.store(false, std::memory_order_release);

                    float src_data[32];
                    for (int i = 0; i < 32; ++i) {
                        src_data[i] = static_cast<float>(i + 1) * 0.25f;
                    }
                    ggml_tensor * tensors[2] = { t0, t1 };
                    const size_t offsets[2] = { 0, 0 };
                    const size_t sizes[2] = { 16 * sizeof(float), 16 * sizeof(float) };
                    const size_t data_offsets[2] = { 0, 16 * sizeof(float) };

                    ggml_backend_tensor_set_n(tensors, src_data, offsets, sizes, data_offsets, 2);

                    expect(bctx0->weights_dirty.load() && bctx1->weights_dirty.load(),
                           "set_tensor_n fallback marks EVERY sub-buffer dirty");

                    float got_data[32] = {};
                    const ggml_tensor * ctensors[2] = { t0, t1 };
                    ggml_backend_tensor_get_n(ctensors, got_data, offsets, sizes, data_offsets, 2);
                    expect(std::memcmp(src_data, got_data, sizeof(src_data)) == 0,
                           "set_tensor_n / get_tensor_n roundtrip matches across sub-buffers");

                    // Same tensor, uniform stride: the core takes the set_tensor_2d branch, which
                    // loops over set_tensor because set_tensor_2d is NULL.
                    {
                        float strided_src[16];
                        for (int i = 0; i < 16; ++i) {
                            strided_src[i] = -static_cast<float>(i + 1);
                        }
                        bctx0->weights_dirty.store(false, std::memory_order_release);
                        ggml_tensor * same[2] = { t0, t0 };
                        const ggml_tensor * csame[2] = { t0, t0 };
                        const size_t s_off[2]  = { 0, 8 * sizeof(float) };
                        const size_t s_size[2] = { 8 * sizeof(float), 8 * sizeof(float) };
                        const size_t s_data[2] = { 0, 8 * sizeof(float) };
                        ggml_backend_tensor_set_n(same, strided_src, s_off, s_size, s_data, 2);
                        expect(bctx0->weights_dirty.load(), "set_tensor_n 2D branch marks the buffer dirty");
                        float strided_got[16] = {};
                        ggml_backend_tensor_get_n(csame, strided_got, s_off, s_size, s_data, 2);
                        expect(std::memcmp(strided_src, strided_got, sizeof(strided_src)) == 0,
                               "set_tensor_n / get_tensor_n 2D branch roundtrip matches");
                    }

                    // cpy_tensor_n == NULL: the core copies tensor by tensor through cpy_tensor.
                    {
                        ggml_tensor * d0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                        ggml_tensor * d1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 16);
                        expect(ggml_backend_tensor_alloc(b0, d0, static_cast<char *>(ggml_backend_buffer_get_base(b0)) + 1024) == GGML_STATUS_SUCCESS &&
                               ggml_backend_tensor_alloc(b1, d1, static_cast<char *>(ggml_backend_buffer_get_base(b1)) + 1024) == GGML_STATUS_SUCCESS,
                               "copy destinations allocated in both sub-buffers");
                        bctx0->weights_dirty.store(false, std::memory_order_release);
                        bctx1->weights_dirty.store(false, std::memory_order_release);
                        const ggml_tensor * srcs[2] = { t0, t1 };
                        ggml_tensor * dsts[2] = { d0, d1 };
                        ggml_backend_tensor_copy_n(srcs, dsts, 2);
                        expect(bctx0->weights_dirty.load() && bctx1->weights_dirty.load(),
                               "cpy_tensor_n fallback marks every destination sub-buffer dirty");
                        expect(std::memcmp(t0->data, d0->data, ggml_nbytes(t0)) == 0 &&
                               std::memcmp(t1->data, d1->data, ggml_nbytes(t1)) == 0,
                               "cpy_tensor_n fallback copies every tensor byte for byte");
                    }
                }
                ggml_free(ctx);
                ggml_backend_buffer_free(mbuf);
            } else {
                ggml_backend_buffer_free(b0);
                ggml_backend_buffer_free(b1);
            }
        } else {
            ggml_backend_buffer_free(b0);
            ggml_backend_buffer_free(b1);
        }
        expect(dev_ctx.allocated_bytes.load() == before_bytes, "multi_buffer free restores allocated_bytes");
    }
#endif
}

struct OpFixtures {
    ggml_context * ctx = nullptr;

    ggml_tensor * w_q4k   = nullptr;
    ggml_tensor * w_q80   = nullptr;
    ggml_tensor * w_nvfp4 = nullptr;
    ggml_tensor * w_f32   = nullptr;
    ggml_tensor * x       = nullptr;

    ggml_tensor * mm_q4k_valid      = nullptr;
    ggml_tensor * mm_q4k_scale      = nullptr;
    ggml_tensor * mm_q4k_inp_scale  = nullptr;
    ggml_tensor * mm_q4k_extra4     = nullptr;
    ggml_tensor * mm_q4k_prec_f32   = nullptr;
    ggml_tensor * mm_q80            = nullptr;
    ggml_tensor * mm_nvfp4          = nullptr;
    ggml_tensor * mm_f32            = nullptr;

    ggml_tensor * w3_q4k   = nullptr;
    ggml_tensor * w3_q80   = nullptr;
    ggml_tensor * w3_nvfp4 = nullptr;
    ggml_tensor * x_id     = nullptr;
    ggml_tensor * ids      = nullptr;

    ggml_tensor * mmid_q4k_valid     = nullptr;
    ggml_tensor * mmid_q4k_scale     = nullptr;
    ggml_tensor * mmid_q4k_inp_scale = nullptr;
    ggml_tensor * mmid_q4k_prec_f32  = nullptr;
    ggml_tensor * mmid_q80           = nullptr;
    ggml_tensor * mmid_nvfp4         = nullptr;

    ggml_tensor * fa_valid    = nullptr;
    ggml_tensor * fa_prec_f32 = nullptr;
    ggml_tensor * fa_sinks    = nullptr;

#if GGML_BACKEND_API_VERSION >= 3
    ggml_tensor * mm_q4k_src1_f32   = nullptr;
    ggml_tensor * mmid_q4k_src1_f32 = nullptr;
    ggml_tensor * mm_nvfp4_ext      = nullptr;
    ggml_tensor * mmid_nvfp4_ext    = nullptr;
    ggml_tensor * fa_kv_rows        = nullptr;
    ggml_tensor * fa_indexed_bias   = nullptr;
#endif

    explicit OpFixtures(ggml_backend_buffer_type_t alloc_buft = nullptr,
                        ggml_backend_buffer_t *    out_buf    = nullptr) {
        ctx = make_ctx(32u * 1024u * 1024u);
        const int64_t K = 256;
        const int64_t N = 256;
        const int64_t M = 64;
        const int64_t E = 4;
        const int64_t TK = 2;

        w_q4k   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K,  K, N);
        w_q80   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0,  K, N);
        w_nvfp4 = ggml_new_tensor_2d(ctx, GGML_TYPE_NVFP4, K, N);
        w_f32   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, N);
        x       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,   K, M);

        ggml_tensor * s_scalar = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
        ggml_tensor * s_expert = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, E);
        ggml_tensor * s_in     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

        mm_q4k_valid = ggml_mul_mat(ctx, w_q4k, x);

        mm_q4k_scale = ggml_mul_mat(ctx, w_q4k, x);
        mm_q4k_scale->src[2] = s_scalar;

        mm_q4k_inp_scale = ggml_mul_mat(ctx, w_q4k, x);
        mm_q4k_inp_scale->src[3] = s_in;

        mm_q4k_extra4 = ggml_mul_mat(ctx, w_q4k, x);
        mm_q4k_extra4->src[4] = s_scalar;

        mm_q4k_prec_f32 = ggml_mul_mat(ctx, w_q4k, x);
#if GGML_BACKEND_API_VERSION >= 3
        ggml_prec_set_acc(mm_q4k_prec_f32, GGML_PREC_F32);
#else
        ggml_mul_mat_set_prec(mm_q4k_prec_f32, GGML_PREC_F32);
#endif

        mm_q80 = ggml_mul_mat(ctx, w_q80, x);

        mm_nvfp4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
        mm_nvfp4->op = GGML_OP_MUL_MAT;
        mm_nvfp4->src[0] = w_nvfp4;
        mm_nvfp4->src[1] = x;

        mm_f32 = ggml_mul_mat(ctx, w_f32, x);

        w3_q4k   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K,  K, N, E);
        w3_q80   = ggml_new_tensor_3d(ctx, GGML_TYPE_Q8_0,  K, N, E);
        w3_nvfp4 = ggml_new_tensor_3d(ctx, GGML_TYPE_NVFP4, K, N, E);
        x_id     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,   K, TK, M);
        ids      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,   TK, M);

        mmid_q4k_valid = ggml_mul_mat_id(ctx, w3_q4k, x_id, ids);

        mmid_q4k_scale = ggml_mul_mat_id(ctx, w3_q4k, x_id, ids);
        mmid_q4k_scale->src[3] = s_expert;

        mmid_q4k_inp_scale = ggml_mul_mat_id(ctx, w3_q4k, x_id, ids);
        mmid_q4k_inp_scale->src[4] = s_in;

        mmid_q4k_prec_f32 = ggml_mul_mat_id(ctx, w3_q4k, x_id, ids);
#if GGML_BACKEND_API_VERSION >= 3
        ggml_prec_set_acc(mmid_q4k_prec_f32, GGML_PREC_F32);
#else
        ggml_set_op_params_i32(mmid_q4k_prec_f32, 0, static_cast<int32_t>(GGML_PREC_F32));
#endif

        mmid_q80 = ggml_mul_mat_id(ctx, w3_q80, x_id, ids);

        mmid_nvfp4 = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, TK, M);
        mmid_nvfp4->op = GGML_OP_MUL_MAT_ID;
        mmid_nvfp4->src[0] = w3_nvfp4;
        mmid_nvfp4->src[1] = x_id;
        mmid_nvfp4->src[2] = ids;

        const int64_t D = 64, H = 4, KV = 64;
        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, M, H, 1);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KV, H, 1);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KV, H, 1);
        ggml_tensor * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, H);
        const float fa_scale = 1.0f / std::sqrt(static_cast<float>(D));

        fa_valid = ggml_flash_attn_ext(ctx, q, k, v, nullptr, fa_scale, 0.0f, 0.0f);

        fa_prec_f32 = ggml_flash_attn_ext(ctx, q, k, v, nullptr, fa_scale, 0.0f, 0.0f);
#if GGML_BACKEND_API_VERSION >= 3
        ggml_prec_set_acc(fa_prec_f32, GGML_PREC_F32); // v3 has no ggml_flash_attn_ext_set_prec
#else
        ggml_flash_attn_ext_set_prec(fa_prec_f32, GGML_PREC_F32);
#endif

        fa_sinks = ggml_flash_attn_ext(ctx, q, k, v, nullptr, fa_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_sinks(fa_sinks, sinks);

#if GGML_BACKEND_API_VERSION >= 3
        mm_q4k_src1_f32 = ggml_mul_mat(ctx, w_q4k, x);
        ggml_prec_set_src(mm_q4k_src1_f32, GGML_PREC_F32, 1);

        mmid_q4k_src1_f32 = ggml_mul_mat_id(ctx, w3_q4k, x_id, ids);
        ggml_prec_set_src(mmid_q4k_src1_f32, GGML_PREC_F32, 1);

        mm_nvfp4_ext = ggml_mul_mat_ext(ctx, w_nvfp4, x, s_scalar, nullptr);
        mmid_nvfp4_ext = ggml_mul_mat_id_ext(ctx, w3_nvfp4, x_id, ids, s_expert, s_in);

        ggml_tensor * mask    = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, KV, M, 1, 1);
        ggml_tensor * kv_rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KV, 1);
        fa_kv_rows = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, kv_rows, fa_scale, 0.0f, 0.0f);

        ggml_tensor * bias_table   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 8, H, M);
        ggml_tensor * bias_indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, KV, M);
        fa_indexed_bias = ggml_flash_attn_ext(ctx, q, k, v, mask, fa_scale, 0.0f, 0.0f);
        ggml_flash_attn_ext_add_indexed_bias(fa_indexed_bias, bias_table, bias_indices);
#endif

        if (alloc_buft && out_buf) {
            *out_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, alloc_buft);
        }
    }

    ~OpFixtures() {
        ggml_free(ctx);
    }
};

void test_exec_engine_claim_checks() {
    std::fprintf(stderr, "\n[test] 3. XdnaExecEngine claim checks (hardware-free)\n");

    // MUL_MAT_ID only has the opt-in T2 path. Enable it so the MoE rejections below come from
    // the guards under test and not from the "no kernel path" shape gate (see test 5).
    EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
    setenv("GGML_XDNA_ALLOW_T2", "1", 1);
    xdna::XdnaConfig::reload_from_env();

    xdna::XdnaDeviceContext dev_ctx;
    dev_ctx.xrt_available = false;
    xdna::XdnaExecEngine engine(&dev_ctx);

    expect(!engine.has_xclbin_for_dtype(GGML_TYPE_Q8_0),  "has_xclbin_for_dtype rejects Q8_0");
    expect(!engine.has_xclbin_for_dtype(GGML_TYPE_NVFP4), "has_xclbin_for_dtype rejects NVFP4");
    expect(!engine.has_xclbin_for_dtype(GGML_TYPE_F32),   "has_xclbin_for_dtype rejects F32");

    OpFixtures fx;

    // Positive controls
    expect(engine.supports_mul_mat_shape(fx.mm_q4k_valid),   "supports_mul_mat_shape accepts valid Q4_K MUL_MAT");
    expect(engine.supports_mul_mat_shape(fx.mmid_q4k_valid), "supports_mul_mat_shape accepts valid Q4_K MUL_MAT_ID");
    expect(engine.supports_flash_attn_shape(fx.fa_valid),    "supports_flash_attn_shape accepts valid FLASH_ATTN_EXT");

    // Rejections
    expect(!engine.supports_mul_mat_shape(fx.mm_q4k_scale),      "supports_mul_mat_shape rejects MUL_MAT with src[2] .scale");
    expect(!engine.supports_mul_mat_shape(fx.mm_q4k_inp_scale),  "supports_mul_mat_shape rejects MUL_MAT with src[3] input_scale");
    expect(!engine.supports_mul_mat_shape(fx.mm_q4k_extra4),     "supports_mul_mat_shape rejects MUL_MAT with src[4]");
    expect(!engine.supports_mul_mat_shape(fx.mm_q4k_prec_f32),   "supports_mul_mat_shape rejects MUL_MAT with GGML_PREC_F32");
    expect(!engine.supports_mul_mat_shape(fx.mm_q80),            "supports_mul_mat_shape rejects Q8_0 MUL_MAT");
    expect(!engine.supports_mul_mat_shape(fx.mm_nvfp4),          "supports_mul_mat_shape rejects NVFP4 MUL_MAT");

    expect(!engine.supports_mul_mat_shape(fx.mmid_q4k_scale),     "supports_mul_mat_shape rejects MUL_MAT_ID with src[3] .scale");
    expect(!engine.supports_mul_mat_shape(fx.mmid_q4k_inp_scale), "supports_mul_mat_shape rejects MUL_MAT_ID with src[4] input_scale");
    expect(!engine.supports_mul_mat_shape(fx.mmid_q4k_prec_f32),  "supports_mul_mat_shape rejects MUL_MAT_ID with GGML_PREC_F32");
    expect(!engine.supports_mul_mat_shape(fx.mmid_q80),           "supports_mul_mat_shape rejects Q8_0 MUL_MAT_ID");
    expect(!engine.supports_mul_mat_shape(fx.mmid_nvfp4),         "supports_mul_mat_shape rejects NVFP4 MUL_MAT_ID");

    expect(ggml_flash_attn_ext_get_prec(fx.fa_prec_f32) == GGML_PREC_F32, "FA fixture really requests GGML_PREC_F32");
    expect(ggml_get_op_params_f32(fx.fa_prec_f32, 0) == ggml_get_op_params_f32(fx.fa_valid, 0),
           "FA fixture keeps its scale (op_params[0])");
    expect(!engine.supports_flash_attn_shape(fx.fa_prec_f32), "supports_flash_attn_shape rejects FLASH_ATTN_EXT with GGML_PREC_F32");
    expect(!engine.supports_flash_attn_shape(fx.fa_sinks),    "supports_flash_attn_shape rejects FLASH_ATTN_EXT with sinks");

#if GGML_BACKEND_API_VERSION >= 3
    expect(!engine.supports_mul_mat_shape(fx.mm_q4k_src1_f32),   "supports_mul_mat_shape rejects MUL_MAT src1 GGML_PREC_F32");
    expect(!engine.supports_mul_mat_shape(fx.mmid_q4k_src1_f32), "supports_mul_mat_shape rejects MUL_MAT_ID src1 GGML_PREC_F32");
    expect(!engine.supports_mul_mat_shape(fx.mm_nvfp4_ext),      "supports_mul_mat_shape rejects ggml_mul_mat_ext NVFP4");
    expect(!engine.supports_mul_mat_shape(fx.mmid_nvfp4_ext),    "supports_mul_mat_shape rejects ggml_mul_mat_id_ext NVFP4");
    expect(!engine.supports_flash_attn_shape(fx.fa_kv_rows),     "supports_flash_attn_shape rejects ggml_flash_attn_ext_rows (src[5])");
    expect(!engine.supports_flash_attn_shape(fx.fa_indexed_bias), "supports_flash_attn_shape rejects indexed bias (src[6]/src[7])");
#endif
}

void check_supports_op_mode(ggml_backend_dev_t dev, const OpFixtures & fx, const char * mode_name, bool accel) {
    char label[256];
    auto lbl = [&](const char * msg) -> const char * {
        std::snprintf(label, sizeof(label), "[%s] %s", mode_name, msg);
        return label;
    };

    // Positive controls
    expect(ggml_backend_dev_supports_op(dev, fx.mm_q4k_valid),   lbl("accepts valid Q4_K MUL_MAT"));
    if (!accel) {
        expect(ggml_backend_dev_supports_op(dev, fx.mmid_q4k_valid), lbl("accepts valid Q4_K MUL_MAT_ID"));
    } else {
        // D5=0: ACCEL only claims MUL_MAT_ID when GGML_XDNA_CLAIM_MUL_MAT_ID is set
        // (or the opt-in T2 MoE path is on). Assert both sides of the gate.
        EnvRestore restore_claim("GGML_XDNA_CLAIM_MUL_MAT_ID");
        EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
        unsetenv("GGML_XDNA_CLAIM_MUL_MAT_ID");
        unsetenv("GGML_XDNA_ALLOW_T2");
        xdna::XdnaConfig::reload_from_env();
        expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q4k_valid),
               lbl("rejects valid Q4_K MUL_MAT_ID when the claim is off"));
        setenv("GGML_XDNA_CLAIM_MUL_MAT_ID", "1", 1);
        xdna::XdnaConfig::reload_from_env();
        expect(ggml_backend_dev_supports_op(dev, fx.mmid_q4k_valid),
               lbl("accepts valid Q4_K MUL_MAT_ID when the claim is on"));
        unsetenv("GGML_XDNA_CLAIM_MUL_MAT_ID");
        xdna::XdnaConfig::reload_from_env();
    }
    expect(ggml_backend_dev_supports_op(dev, fx.fa_valid),       lbl("accepts valid FLASH_ATTN_EXT (FA enabled)"));
    if (!accel) {
        expect(ggml_backend_dev_supports_op(dev, fx.mm_f32),     lbl("IGPU/HAX accepts unscaled F32 MUL_MAT"));
    } else {
        expect(!ggml_backend_dev_supports_op(dev, fx.mm_f32),    lbl("ACCEL rejects F32 MUL_MAT"));
    }

    // Scale / input_scale / extra src rejections
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q4k_scale),      lbl("rejects MUL_MAT with src[2] .scale"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q4k_inp_scale),  lbl("rejects MUL_MAT with src[3] input_scale"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q4k_extra4),     lbl("rejects MUL_MAT with src[4]"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q4k_scale),     lbl("rejects MUL_MAT_ID with src[3] .scale"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q4k_inp_scale), lbl("rejects MUL_MAT_ID with src[4] input_scale"));

    // GGML_PREC_F32 rejections
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q4k_prec_f32),   lbl("rejects MUL_MAT GGML_PREC_F32"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q4k_prec_f32), lbl("rejects MUL_MAT_ID GGML_PREC_F32"));
    expect(!ggml_backend_dev_supports_op(dev, fx.fa_prec_f32),      lbl("rejects FLASH_ATTN_EXT GGML_PREC_F32"));

    // Unsupported dtypes (Q8_0, NVFP4)
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q80),     lbl("rejects Q8_0 MUL_MAT"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q80),   lbl("rejects Q8_0 MUL_MAT_ID"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_nvfp4),   lbl("rejects NVFP4 MUL_MAT"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_nvfp4), lbl("rejects NVFP4 MUL_MAT_ID"));

    expect(!ggml_backend_dev_offload_op(dev, fx.mm_q4k_valid), lbl("offload_op returns false"));

#if GGML_BACKEND_API_VERSION >= 3
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_q4k_src1_f32),   lbl("rejects MUL_MAT src1 GGML_PREC_F32"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_q4k_src1_f32), lbl("rejects MUL_MAT_ID src1 GGML_PREC_F32"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mm_nvfp4_ext),      lbl("rejects ggml_mul_mat_ext NVFP4"));
    expect(!ggml_backend_dev_supports_op(dev, fx.mmid_nvfp4_ext),    lbl("rejects ggml_mul_mat_id_ext NVFP4"));
#endif
}

void test_device_supports_op_rejections() {
    std::fprintf(stderr, "\n[test] 4. ggml_backend_dev_supports_op rejections (ACCEL & IGPU)\n");

    EnvRestore restore_mode("GGML_XDNA_MODE");
    EnvRestore restore_fa("GGML_XDNA_ENABLE_FA");

    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    expect(reg != nullptr, "XDNA reg available");
    if (!reg) {
        return;
    }
    expect(reg->api_version == GGML_BACKEND_API_VERSION, "reg api_version matches GGML_BACKEND_API_VERSION");

    if (ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "  [SKIP] no /dev/accel/accel* device node present; device supports_op checks skipped\n");
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    expect(dev != nullptr, "XDNA0 device available");
    if (!dev) {
        return;
    }

#if GGML_BACKEND_API_VERSION >= 3
    {
        struct ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        expect(!props.caps.fast_async_host_input, "v3 caps.fast_async_host_input == false");
    }
#endif

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "XDNA_Host buft available");
    if (!buft) {
        return;
    }

    ggml_backend_buffer_t buf = nullptr;
    OpFixtures fx(buft, &buf);
    expect(buf != nullptr, "probe fixtures allocated in XDNA_Host");
    if (!buf) {
        return;
    }

    set_mode_env("accel", "1");
    check_supports_op_mode(dev, fx, "ACCEL", true);

    set_mode_env(nullptr, "1");
    check_supports_op_mode(dev, fx, "IGPU", false);

    // Also verify FLASH_ATTN_EXT GGML_PREC_F32 rejected when FA is disabled.
    set_mode_env(nullptr, nullptr);
    expect(!ggml_backend_dev_supports_op(dev, fx.fa_prec_f32), "[IGPU FA=0] rejects FLASH_ATTN_EXT GGML_PREC_F32");

    ggml_backend_buffer_free(buf);
}

struct TempDir {
    std::filesystem::path path;

    TempDir() {
        char tmpl[] = "/tmp/ggml-xdna-test-XXXXXX";
        if (const char * d = mkdtemp(tmpl)) {
            path = d;
        }
    }

    ~TempDir() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    }

    // The shape gate only asks whether a bundle is installed; empty files are enough for that.
    void add_bundle(const char * stem) const {
        std::ofstream((path / (std::string(stem) + ".xclbin")).string());
        std::ofstream((path / (std::string(stem) + ".insts.bin")).string());
    }
};

void test_mul_mat_shape_gate() {
    std::fprintf(stderr, "\n[test] 5. MUL_MAT / MUL_MAT_ID shape gate (incl. Inkling dimensions)\n");

    EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
    EnvRestore restore_cache("GGML_XDNA_CACHE_DIR");
    EnvRestore restore_prof_dir("GGML_XDNA_PROFILE_DIR");
    EnvRestore restore_prof("GGML_XDNA_PROFILE");

    TempDir tmp;
    expect(!tmp.path.empty(), "temporary bundle directory created");
    if (tmp.path.empty()) {
        return;
    }
    unsetenv("GGML_XDNA_ALLOW_T2");
    unsetenv("GGML_XDNA_PROFILE");
    unsetenv("GGML_XDNA_PROFILE_DIR");
    setenv("GGML_XDNA_CACHE_DIR", tmp.path.c_str(), 1); // hides the user's installed bundles
    xdna::XdnaConfig::reload_from_env();

    xdna::XdnaDeviceContext dev_ctx;
    dev_ctx.xrt_available = false;
    xdna::XdnaExecEngine engine(&dev_ctx);

    // no_alloc metadata only: nothing here is ever backed by memory.
    ggml_context * ctx = make_ctx();
    constexpr int64_t M = 64;
    auto mm = [&](ggml_type type, int64_t K, int64_t N) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
        if (type != GGML_TYPE_NVFP4) {
            return ggml_mul_mat(ctx, w, x);
        }
        ggml_tensor * out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
        out->op     = GGML_OP_MUL_MAT;
        out->src[0] = w;
        out->src[1] = x;
        return out;
    };
    auto moe = [&](ggml_type type, int64_t K, int64_t N) {
        constexpr int64_t E = 128, TOP = 8;
        ggml_tensor * w   = ggml_new_tensor_3d(ctx, type, K, N, E);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, TOP, M);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, TOP, M);
        if (type != GGML_TYPE_NVFP4) {
            return ggml_mul_mat_id(ctx, w, x, ids);
        }
        ggml_tensor * out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, N, TOP, M);
        out->op     = GGML_OP_MUL_MAT_ID;
        out->src[0] = w;
        out->src[1] = x;
        out->src[2] = ids;
        return out;
    };

    char label[160];
    auto check = [&](const char * what, const ggml_tensor * op, bool want, bool want_no_kernel) {
        bool       no_kernel = !want_no_kernel;
        const bool got       = engine.supports_mul_mat_shape(op, &no_kernel);
        std::snprintf(label, sizeof(label), "shape gate %s %s", want ? "accepts" : "rejects", what);
        expect(got == want, label);
        std::snprintf(label, sizeof(label), "shape gate no_npu_kernel == %d for %s", int(want_no_kernel), what);
        expect(no_kernel == want_no_kernel, label);
    };

    ggml_tensor * q4k_ok        = mm(GGML_TYPE_Q4_K, 2304, 3072);
    ggml_tensor * q4k_sq        = mm(GGML_TYPE_Q4_K, 2304, 2304);
    ggml_tensor * q4k_n384      = mm(GGML_TYPE_Q4_K, 2304, 384);
    ggml_tensor * q6k_n384      = mm(GGML_TYPE_Q6_K, 2304, 384);
    ggml_tensor * q4k_n48       = mm(GGML_TYPE_Q4_K, 2304, 48);
    ggml_tensor * q4k_lmhead    = mm(GGML_TYPE_Q4_K, 2304, 201024);
    ggml_tensor * q5k_lmhead    = mm(GGML_TYPE_Q5_K, 2304, 201024);
    ggml_tensor * q6k_lmhead    = mm(GGML_TYPE_Q6_K, 2304, 201024);
    ggml_tensor * bf16_lmhead   = mm(GGML_TYPE_BF16, 2304, 201024);
    ggml_tensor * bf16_k1152    = mm(GGML_TYPE_BF16, 1152, 2304);
    ggml_tensor * f16_k1152_384 = mm(GGML_TYPE_F16, 1152, 384);
    ggml_tensor * q40_k1152     = mm(GGML_TYPE_Q4_0, 1152, 2304);
    ggml_tensor * bf16_k1100    = mm(GGML_TYPE_BF16, 1100, 2304);
    ggml_tensor * moe_q5k       = moe(GGML_TYPE_Q5_K, 2304, 2304);
    ggml_tensor * moe_bf16_k1152 = moe(GGML_TYPE_BF16, 1152, 2304);
    ggml_tensor * moe_q4k_bigk  = moe(GGML_TYPE_Q4_K, 4352, 2304);

    // ---- default config: only static T1 bundles can run --------------------
    check("Q4_K K=2304 N=3072", q4k_ok, true, false);
    check("Q4_K K=2304 N=2304", q4k_sq, true, false);
    check("Q6_K K=2304 N=384 (multiple of 128)", q6k_n384, true, false);
    check("Q4_K K=2304 N=384 without a 4-column bundle", q4k_n384, false, true);
    check("Q4_K K=2304 N=48", q4k_n48, false, true);
    check("Q4_K N=201024", q4k_lmhead, false, true);
    check("Q5_K N=201024", q5k_lmhead, false, true);
    check("Q6_K N=201024", q6k_lmhead, false, true);
    check("BF16 N=201024", bf16_lmhead, false, true);
    check("BF16 K=1152 without a bundle", bf16_k1152, false, true);
    check("F16 K=1152 N=384", f16_k1152_384, false, true);
    check("Q4_0 K=1152 (no T1 dtype)", q40_k1152, false, true);
    check("BF16 K=1100 (not a multiple of 64)", bf16_k1100, false, false);
    check("MUL_MAT_ID Q5_K 2304x2304 (no T1 MoE path)", moe_q5k, false, true);
    check("MUL_MAT_ID BF16 K=1152", moe_bf16_k1152, false, true);

    // Inkling's real dtypes at those dimensions: rejected by dtype, before the shape gate.
    check("Inkling attn_rel Q8_0 2304x384", mm(GGML_TYPE_Q8_0, 2304, 384), false, false);
    check("Inkling output Q8_0 2304x201024", mm(GGML_TYPE_Q8_0, 2304, 201024), false, false);
    check("Inkling ffn_down Q8_0 1152x2304x128", moe(GGML_TYPE_Q8_0, 1152, 2304), false, false);
    check("Inkling ffn_down NVFP4 1152x2304x128", moe(GGML_TYPE_NVFP4, 1152, 2304), false, false);

    // ---- installed non-default bundles make the exact shape runnable --------
    tmp.add_bundle("q4k_m256_n384_k2304");
    tmp.add_bundle("bf16_m256_n2304_k1152");
    // The bundle search covers <cache>/profiles/..., so point PROFILE_DIR at the files.
    setenv("GGML_XDNA_PROFILE_DIR", tmp.path.c_str(), 1);
    xdna::XdnaConfig::reload_from_env();
    check("Q4_K K=2304 N=384 with an installed bundle", q4k_n384, true, false);
    check("BF16 K=1152 N=2304 with an installed bundle", bf16_k1152, true, false);
    check("Q4_K N=201024 still has no bundle", q4k_lmhead, false, true);
    unsetenv("GGML_XDNA_PROFILE_DIR");

    // ---- opt-in T2: N is padded, MoE allowed up to the K chunk limit --------
    setenv("GGML_XDNA_ALLOW_T2", "1", 1);
    xdna::XdnaConfig::reload_from_env();
    check("T2 Q4_K N=384", q4k_n384, true, false);
    check("T2 BF16 K=1152", bf16_k1152, true, false);
    check("T2 Q4_0 K=1152", q40_k1152, true, false);
    check("T2 MUL_MAT_ID Q5_K 2304x2304", moe_q5k, true, false);
    check("T2 MUL_MAT_ID BF16 K=1152", moe_bf16_k1152, true, false);
    check("T2 MUL_MAT_ID K=4352 > 4096", moe_q4k_bigk, false, true);

    ggml_free(ctx);
}

// The shape gate looks up T1 bundles once per (config, dtype, N, K). Positives are kept: removing
// an installed bundle changes nothing until the config changes. Negatives expire after
// GGML_XDNA_GATE_NEG_TTL_MS, so a bundle installed at runtime is accepted once the TTL has passed.
void test_gate_bundle_cache() {
    std::fprintf(stderr, "\n[test] 7. shape gate bundle lookup is cached per config\n");

    EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
    EnvRestore restore_cache("GGML_XDNA_CACHE_DIR");
    EnvRestore restore_prof_dir("GGML_XDNA_PROFILE_DIR");
    EnvRestore restore_prof("GGML_XDNA_PROFILE");
    EnvRestore restore_neg_ttl("GGML_XDNA_GATE_NEG_TTL_MS");

    TempDir tmp;
    expect(!tmp.path.empty(), "temporary bundle directory created (gate cache)");
    if (tmp.path.empty()) {
        return;
    }
    unsetenv("GGML_XDNA_ALLOW_T2");
    unsetenv("GGML_XDNA_PROFILE");
    setenv("GGML_XDNA_CACHE_DIR", tmp.path.c_str(), 1); // hides the user's installed bundles
    setenv("GGML_XDNA_PROFILE_DIR", tmp.path.c_str(), 1);
    // Large enough that the "still within TTL" check cannot race the TTL on a loaded machine; the
    // expiry sleep adds a margin on top of it.
    constexpr long long NEG_TTL_MS = 2000;
    setenv("GGML_XDNA_GATE_NEG_TTL_MS", std::to_string(NEG_TTL_MS).c_str(), 1); // read by the engine
    xdna::XdnaConfig::reload_from_env();

    tmp.add_bundle("q4k_m256_n384_k2304");

    xdna::XdnaDeviceContext dev_ctx;
    dev_ctx.xrt_available = false;
    xdna::XdnaExecEngine engine(&dev_ctx);

    ggml_context * ctx = make_ctx();
    auto mm = [&](ggml_type type, int64_t K, int64_t N) {
        ggml_tensor * w = ggml_new_tensor_2d(ctx, type, K, N);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 64);
        return ggml_mul_mat(ctx, w, x);
    };
    ggml_tensor * q4k_n384 = mm(GGML_TYPE_Q4_K, 2304, 384); // needs a 4-column bundle
    ggml_tensor * f16_n384 = mm(GGML_TYPE_F16, 1152, 384);  // no bundle installed
    ggml_tensor * bf16_k1152 = mm(GGML_TYPE_BF16, 1152, 2304); // no bundle installed

    // Positive entry: first lookup scans and accepts; the bundle is then removed from disk.
    bool no_kernel = false;
    expect(engine.supports_mul_mat_shape(q4k_n384, &no_kernel) && !no_kernel,
           "gate cache: first lookup accepts installed bundle");
    std::error_code ec;
    std::filesystem::remove(tmp.path / "q4k_m256_n384_k2304.xclbin", ec);
    std::filesystem::remove(tmp.path / "q4k_m256_n384_k2304.insts.bin", ec);
    expect(!std::filesystem::exists(tmp.path / "q4k_m256_n384_k2304.xclbin") &&
               !std::filesystem::exists(tmp.path / "q4k_m256_n384_k2304.insts.bin"),
           "gate cache: bundle files removed before second lookup");
    no_kernel = true;
    expect(engine.supports_mul_mat_shape(q4k_n384, &no_kernel) && !no_kernel,
           "gate cache: second lookup still accepts after bundle removed (no filesystem access)");

    // Negative entry: first lookup rejects; the bundle is then added on disk.
    no_kernel = false;
    expect(!engine.supports_mul_mat_shape(f16_n384, &no_kernel) && no_kernel,
           "gate cache: first lookup rejects missing bundle");
    tmp.add_bundle("f16_m256_n384_k1152");
    no_kernel = false;
    expect(!engine.supports_mul_mat_shape(f16_n384, &no_kernel) && no_kernel,
           "gate cache: lookup rejects immediately after bundle added (negative still within TTL)");
    std::this_thread::sleep_for(std::chrono::milliseconds(NEG_TTL_MS + 500));
    no_kernel = true;
    expect(engine.supports_mul_mat_shape(f16_n384, &no_kernel) && !no_kernel,
           "gate cache: lookup accepts bundle added at runtime once the negative TTL has expired");

    // Concurrent gate calls: cached positive and cached negative answers must agree on every thread.
    // The negative is the unbundled BF16 shape (its own TTL window), so the threads race on a fresh entry.
    std::atomic<int> mismatches{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
        workers.emplace_back([&]() {
            for (int i = 0; i < 200; ++i) {
                bool nk = false;
                if (!engine.supports_mul_mat_shape(q4k_n384, &nk) || nk) {
                    mismatches.fetch_add(1);
                }
                nk = false;
                if (engine.supports_mul_mat_shape(bf16_k1152, &nk) || !nk) {
                    mismatches.fetch_add(1);
                }
            }
        });
    }
    for (std::thread & w : workers) {
        w.join();
    }
    expect(mismatches.load() == 0, "gate cache: concurrent lookups agree on every thread");

    // Config change: a new key is scanned, so the removed bundle is no longer found.
    unsetenv("GGML_XDNA_PROFILE_DIR");
    xdna::XdnaConfig::reload_from_env();
    no_kernel = false;
    expect(!engine.supports_mul_mat_shape(q4k_n384, &no_kernel) && no_kernel,
           "gate cache: config change rescans and rejects removed bundle");

    // bf16 K=1152 N=2304 is also a non-default shape; it stays rejected under the new config.
    no_kernel = false;
    expect(!engine.supports_mul_mat_shape(bf16_k1152, &no_kernel) && no_kernel,
           "gate cache: unbundled BF16 K=1152 still rejected after config change");

    // Key collision: cache "<root>/c|x" with profile_dir "" and cache "<root>/c" with profile_dir "x|"
    // join to the same '|' string. Only the length-prefixed key tells them apart.
    const std::filesystem::path col_cache = tmp.path / "c|x";
    const std::filesystem::path plain_cache = tmp.path / "c";
    std::filesystem::create_directories(col_cache / "profiles" / "shared", ec);
    std::filesystem::create_directories(plain_cache / "profiles" / "shared", ec);
    std::ofstream((col_cache / "profiles" / "shared" / "q4k_m256_n384_k2304.xclbin").string());
    std::ofstream((col_cache / "profiles" / "shared" / "q4k_m256_n384_k2304.insts.bin").string());

    setenv("GGML_XDNA_CACHE_DIR", col_cache.c_str(), 1);
    unsetenv("GGML_XDNA_PROFILE_DIR");
    xdna::XdnaConfig::reload_from_env();
    no_kernel = true;
    expect(engine.supports_mul_mat_shape(q4k_n384, &no_kernel) && !no_kernel,
           "gate key: bundle under cache dir containing '|' is accepted");

    setenv("GGML_XDNA_CACHE_DIR", plain_cache.c_str(), 1);
    setenv("GGML_XDNA_PROFILE_DIR", "x|", 1); // relative and nonexistent: no bundle for this config
    xdna::XdnaConfig::reload_from_env();
    no_kernel = false;
    expect(!engine.supports_mul_mat_shape(q4k_n384, &no_kernel) && no_kernel,
           "gate key: '|' split of another config's cache/profile dir does not reuse its answer");

    ggml_free(ctx);
}

// Reads one counter from the stats JSON after a dump. Returns -1 when the file or key is missing.
// Stats are process-global, so callers compare deltas taken after the file exists.
long long dump_stats_counter(const std::string & stats_path, const char * key) {
    xdna::xdna_stats_dump();
    std::ifstream f(stats_path);
    const std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    const std::string needle = std::string("\"") + key + "\": ";
    const size_t p = json.find(needle);
    return p == std::string::npos ? -1 : std::atoll(json.c_str() + p + needle.size());
}

// Gate and execute path must agree once a negative has expired. The gate's negative is cached
// first, the execute path's negative a little later, so the gate expires first. A bundle installed
// in between must then be found by the execute path too (no cpu_fallbacks_no_bundle).
void test_gate_execute_agreement() {
    std::fprintf(stderr, "\n[test] 8. gate and execute path agree after a negative expires\n");

    EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
    EnvRestore restore_cache("GGML_XDNA_CACHE_DIR");
    EnvRestore restore_prof_dir("GGML_XDNA_PROFILE_DIR");
    EnvRestore restore_prof("GGML_XDNA_PROFILE");
    EnvRestore restore_neg_ttl("GGML_XDNA_GATE_NEG_TTL_MS");
    EnvRestore restore_stats("GGML_XDNA_STATS_OUT");
    EnvRestore restore_mode("GGML_XDNA_MODE");

    TempDir tmp;
    expect(!tmp.path.empty(), "temporary bundle directory created (gate/execute agreement)");
    if (tmp.path.empty()) {
        return;
    }
    const std::string stats_path = (tmp.path / "stats.json").string();
    unsetenv("GGML_XDNA_ALLOW_T2");
    unsetenv("GGML_XDNA_PROFILE");
    setenv("GGML_XDNA_CACHE_DIR", tmp.path.c_str(), 1);
    setenv("GGML_XDNA_PROFILE_DIR", tmp.path.c_str(), 1);
    setenv("GGML_XDNA_STATS_OUT", stats_path.c_str(), 1);
    set_mode_env("accel"); // the execute path reaches the T1 lookup only in ACCEL mode
    // TTL 6000 ms. The gate's negative (t=0) is at least 3000 + 3500 = 6500 ms old at the final
    // gate call, because sleeps only run long, so it has always expired. The execute negative
    // (t>=3000 ms) is ~3500 ms old at the final execute, 2500 ms inside its TTL; that side is
    // checked with a steady clock below so a descheduled host fails loudly instead of passing.
    constexpr long long TTL_MS = 6000;
    setenv("GGML_XDNA_GATE_NEG_TTL_MS", std::to_string(TTL_MS).c_str(), 1);
    xdna::XdnaConfig::reload_from_env(); // stats telemetry and TTL are read from the environment

    xdna::XdnaDeviceContext dev_ctx;
    dev_ctx.xrt_available = false;
    xdna::XdnaExecEngine engine(&dev_ctx); // reads the TTL once, at construction

    ggml_context * ctx = make_ctx();
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 1152, 384); // K % 256 != 0: gate applies
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);
    // Priming shape (BF16 K=1152 N=2304, no bundle installed): its own cache key, so running it
    // does not start the TTL of the F16 key. It makes the stats file exist before any delta.
    ggml_tensor * w_prime   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, 1152, 2304);
    ggml_tensor * x_prime   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 64);
    ggml_tensor * dst_prime = ggml_mul_mat(ctx, w_prime, x_prime);
    ggml_backend_t       cpu = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_cpu_buffer_type());
    expect(cpu != nullptr && buf != nullptr, "agreement: CPU backend and tensors created");
    if (!cpu || !buf) {
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_clear(buf, 0);

    // t=0: gate caches a negative (no bundle yet). Priming execute on the other key.
    bool no_kernel = false;
    expect(!engine.supports_mul_mat_shape(dst, &no_kernel) && no_kernel,
           "agreement: gate caches negative for missing bundle");
    engine.execute_mul_mat(dst_prime, cpu);
    const long long no_bundle_base = dump_stats_counter(stats_path, "cpu_fallbacks_no_bundle");
    expect(no_bundle_base >= 1, "agreement: stats file written by priming no-bundle fallback");

    // t~3000 ms: execute path caches its own negative for the F16 key.
    std::this_thread::sleep_for(std::chrono::milliseconds(3000));
    const auto exec_neg_start = std::chrono::steady_clock::now(); // negative is stamped no earlier
    engine.execute_mul_mat(dst, cpu);
    const long long no_bundle_after_exec = dump_stats_counter(stats_path, "cpu_fallbacks_no_bundle");
    expect(no_bundle_after_exec == no_bundle_base + 1,
           "agreement: execute path records no-bundle fallback while bundle is missing");

    // Install the bundle, then wait until the gate negative has expired but the execute negative
    // has not (execute negative age ~3500 ms < TTL 6000 ms; gate negative age >= 6500 ms > TTL).
    tmp.add_bundle("f16_m256_n384_k1152");
    std::this_thread::sleep_for(std::chrono::milliseconds(3500));

    no_kernel = true;
    expect(engine.supports_mul_mat_shape(dst, &no_kernel) && !no_kernel,
           "agreement: gate accepts bundle installed at runtime after its negative expired");

    const long long no_bundle_before = dump_stats_counter(stats_path, "cpu_fallbacks_no_bundle");
    engine.execute_mul_mat(dst, cpu);
    const long long exec_neg_age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - exec_neg_start).count();
    const long long no_bundle_after = dump_stats_counter(stats_path, "cpu_fallbacks_no_bundle");
    // If the execute negative had expired, the old bug would also pass: make that a failure.
    expect(exec_neg_age_ms < TTL_MS,
           "agreement: execute negative still within TTL at final execute (timing window held)");
    expect(no_bundle_after == no_bundle_before,
           "agreement: execute path finds the bundle the gate accepted (no no-bundle fallback)");

    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_free(ctx);
}

// Runs one unbundled-shape MUL_MAT through ggml_backend_xdna_graph_compute.
void test_unbundled_shape_graph_fallback() {
    std::fprintf(stderr, "\n[test] 6. graph_compute fallback for a shape with no NPU kernel\n");

    EnvRestore restore_mode("GGML_XDNA_MODE");
    EnvRestore restore_t2("GGML_XDNA_ALLOW_T2");
    EnvRestore restore_prof("GGML_XDNA_PROFILE");
    EnvRestore restore_stats("GGML_XDNA_STATS_OUT");

    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    if (!reg || ggml_backend_reg_dev_count(reg) == 0) {
        std::fprintf(stderr, "  [SKIP] no XDNA device\n");
        return;
    }
    TempDir tmp;
    expect(!tmp.path.empty(), "temporary stats directory created");
    if (tmp.path.empty()) {
        return;
    }
    const std::string stats_path = (tmp.path / "stats.json").string();
    setenv("GGML_XDNA_STATS_OUT", stats_path.c_str(), 1);
    unsetenv("GGML_XDNA_ALLOW_T2");
    unsetenv("GGML_XDNA_PROFILE");
    set_mode_env("accel");

    ggml_backend_dev_t dev     = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_t     backend = ggml_backend_dev_init(dev, nullptr);
    expect(backend != nullptr, "XDNA backend initialised");
    if (!backend) {
        return;
    }

    ggml_context * ctx = make_ctx();
    constexpr int64_t K = 256, N = 48, M = 64;
    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * out = ggml_mul_mat(ctx, w, x);
    ggml_backend_buffer_t buf =
        ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_xdna_host_buffer_type(0));
    expect(buf != nullptr, "unbundled-shape tensors allocated in XDNA_Host");
    if (buf) {
        ggml_backend_buffer_clear(buf, 0);
        expect(ggml_backend_dev_supports_op(dev, out), "ACCEL supports_op still claims the unbundled N=48 shape");
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        expect(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "unbundled shape computes");
        xdna::xdna_stats_dump();
        std::ifstream f(stats_path);
        const std::string json((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        expect(json.find("\"cpu_fallbacks_no_bundle\": 1,") != std::string::npos,
               "unbundled shape is counted as cpu_fallbacks_no_bundle");
        expect(json.find("\"npu_t1_dispatches\": 0,") != std::string::npos, "nothing dispatched to the NPU");
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(backend);
}

} // namespace

int main() {
    std::fprintf(stderr, "=== ggml-xdna: test_api_v3_hardening (GGML_BACKEND_API_VERSION=%d) ===\n",
                 GGML_BACKEND_API_VERSION);

    test_zero_size_buffers();
    test_multi_buffer_and_set_tensor_n();
    test_exec_engine_claim_checks();
    test_device_supports_op_rejections();
    test_mul_mat_shape_gate();
    test_gate_bundle_cache();
    test_unbundled_shape_graph_fallback(); // reads absolute stats counters: runs before the agreement test
    test_gate_execute_agreement();          // records stats into the same process-global counters

    std::fprintf(stderr, "\n=== %d checks, %d failure(s) ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::fprintf(stderr, "RESULT: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "RESULT: FAIL\n");
    return 1;
}
