// ggml-xdna — CTest suite: test-xdna-weights-usage
//
// Covers the Wave-1 behavioural gates for libggml-xdna.so:
//
//   1. G-DEV   : mode detection / device registration (IGPU default, ACCEL opt-in,
//                supports_op routing for ADD / GET_ROWS / small-M MUL_MAT / Q4_K+Q6_K MUL_MAT)
//   2. G-WHARN : GGML_BACKEND_BUFFER_USAGE_WEIGHTS + direct raw `read_raw` weight fill
//                (no ggml_backend_tensor_set) for BF16 / F16 / Q4_K / Q6_K at M=1 and M=64
//   3. HAX     : RMS_NORM -> MUL_MAT -> SILU -> ADD mini-transformer graph in IGPU mode
//   4. R-9     : GGML_XDNA_INJECT_FAULT three-strike health latch with CPU failover
//
// All numeric comparisons go through the FP64 reference GEMM in ref_gemm_fp64.hpp.

#include "ggml-xdna.h"
#include "xdna_common.hpp"
#include "ref_gemm_fp64.hpp"

#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
// Tiny test harness
// ============================================================================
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

ggml_context * make_ctx(size_t bytes = 64u * 1024u * 1024u) {
    ggml_init_params params = { bytes, nullptr, /*no_alloc=*/true };
    return ggml_init(params);
}

ggml_backend_dev_t xdna_dev0() {
    ggml_backend_reg_t reg = ggml_backend_xdna_reg();
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        return nullptr;
    }
    return ggml_backend_reg_dev_get(reg, 0);
}

void set_mode(const char * mode) {
    if (mode == nullptr) {
        unsetenv("GGML_XDNA_MODE");
    } else {
        setenv("GGML_XDNA_MODE", mode, 1);
    }
    xdna::XdnaConfig::reload_from_env();
}

void fill_weights(std::vector<float> & wf, int64_t K, int64_t N) {
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t k = 0; k < K; ++k) {
            wf[static_cast<size_t>(n) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                0.05f * std::sin(0.11f * static_cast<float>(n) + 0.07f * static_cast<float>(k)) +
                0.01f * static_cast<float>((k * 7 + n * 13) % 11 - 5);
        }
    }
}

void fill_activations(std::vector<float> & af, int64_t K, int64_t M) {
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t k = 0; k < K; ++k) {
            af[static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(k)] =
                0.8f * std::cos(0.013f * static_cast<float>(k) + 0.37f * static_cast<float>(m)) +
                0.1f * static_cast<float>((k + 3 * m) % 5);
        }
    }
}

// ============================================================================
// 1. G-DEV: mode + registration + supports_op routing
// ============================================================================
void test_g_dev_mode_and_registration() {
    std::fprintf(stderr, "\n[test] G-DEV: mode & registration\n");

    // ---- Default mode: GGML_XDNA_MODE unset -> IGPU ------------------------
    set_mode(nullptr);

    expect(ggml_backend_xdna_get_device_count() >= 1, "G-DEV device count >= 1");

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "G-DEV device 0 is registered");
    if (dev == nullptr) {
        return;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    expect(reg != nullptr, "G-DEV device has a backend reg");
    if (reg != nullptr) {
        const char * name = ggml_backend_reg_name(reg);
        expect(name != nullptr && std::strcmp(name, GGML_XDNA_NAME) == 0, "G-DEV reg name == XDNA");
    }

    expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU,
           "G-DEV default mode reports GGML_BACKEND_DEVICE_TYPE_IGPU");
    expect(ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU,
           "G-DEV never reports GGML_BACKEND_DEVICE_TYPE_GPU");

    // ---- ACCEL mode --------------------------------------------------------
    set_mode("accel");
    dev = xdna_dev0();
    expect(dev != nullptr, "G-DEV accel: device 0 is registered");
    if (dev == nullptr) {
        set_mode(nullptr);
        return;
    }
    expect(xdna::XdnaConfig::get().accel_mode, "G-DEV accel: XdnaConfig::accel_mode is set");
    expect(ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL,
           "G-DEV accel mode reports GGML_BACKEND_DEVICE_TYPE_ACCEL");

    // Build the op probes in XDNA_Host buffers so supports_op sees production tensors.
    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "G-DEV XDNA_Host buffer type");
    if (buft != nullptr) {
        ggml_context * ctx = make_ctx();
        const int64_t K = 512;
        const int64_t N = 512;

        ggml_tensor * w_q4k  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
        ggml_tensor * w_q6k  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, K, N);
        ggml_tensor * w_f16  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16,  K, N);
        ggml_tensor * x1     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
        ggml_tensor * x64    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 64);
        ggml_tensor * emb    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 128);
        ggml_tensor * ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);

        ggml_tensor * mm_q4k_m1  = ggml_mul_mat(ctx, w_q4k, x1);
        ggml_tensor * mm_q4k_m64 = ggml_mul_mat(ctx, w_q4k, x64);
        ggml_tensor * mm_q6k_m64 = ggml_mul_mat(ctx, w_q6k, x64);
        ggml_tensor * mm_f16_m1  = ggml_mul_mat(ctx, w_f16, x1);
        ggml_tensor * add        = ggml_add(ctx, mm_q4k_m64, mm_q4k_m64);
        ggml_tensor * get_rows   = ggml_get_rows(ctx, emb, ids);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        expect(buf != nullptr, "G-DEV probe tensors allocated in XDNA_Host");
        if (buf != nullptr) {
            expect(!ggml_backend_dev_supports_op(dev, mm_q4k_m1),
                   "G-DEV accel rejects M=1 MUL_MAT (Q4_K)");
            expect(!ggml_backend_dev_supports_op(dev, mm_f16_m1),
                   "G-DEV accel rejects M=1 MUL_MAT (F16)");
            expect(ggml_backend_dev_supports_op(dev, mm_q4k_m64),
                   "G-DEV accel accepts M=64 MUL_MAT (Q4_K)");
            expect(ggml_backend_dev_supports_op(dev, mm_q6k_m64),
                   "G-DEV accel accepts M=64 MUL_MAT (Q6_K)");
            expect(!ggml_backend_dev_supports_op(dev, add),
                   "G-DEV accel rejects GGML_OP_ADD (must stay on CPU buffers)");
            expect(!ggml_backend_dev_supports_op(dev, get_rows),
                   "G-DEV accel rejects GGML_OP_GET_ROWS");
            expect(!ggml_backend_dev_offload_op(dev, mm_q4k_m64),
                   "G-DEV offload_op always false");

            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }

    // ---- IGPU (default) accepts MUL_MAT and (via HAX) non-matmul ops -------
    set_mode(nullptr);
    dev = xdna_dev0();
    if (dev != nullptr) {
        ggml_context * ctx = make_ctx();
        const int64_t K = 512;
        const int64_t N = 512;
        ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
        ggml_tensor * x64 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 64);
        ggml_tensor * mm  = ggml_mul_mat(ctx, w, x64);
        ggml_tensor * add = ggml_add(ctx, mm, mm);

        ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
        ggml_backend_buffer_t buf = (buft != nullptr) ? ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft) : nullptr;
        expect(buf != nullptr, "G-DEV IGPU probe tensors allocated in XDNA_Host");
        if (buf != nullptr) {
            expect(ggml_backend_dev_supports_op(dev, mm), "G-DEV IGPU accepts M=64 MUL_MAT (Q4_K)");
            expect(ggml_backend_dev_supports_op(dev, add), "G-DEV IGPU/HAX accepts GGML_OP_ADD");
            ggml_backend_buffer_free(buf);
        }
        ggml_free(ctx);
    }
}

// ============================================================================
// 2. G-WHARN: WEIGHTS usage + direct read_raw weight population
// ============================================================================
void run_g_wharn_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft,
                      ggml_type wtype, int64_t K, int64_t N, int64_t M) {
    const char * tname = ggml_type_name(wtype);
    char label[192];

    ggml_context * ctx = make_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx, wtype, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);
    ggml_set_name(w, "w");
    ggml_set_name(x, "x");
    ggml_set_name(y, "y");

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: buffer allocated", tname, (long long) M);
    expect(buf != nullptr, label);
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    expect(ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS,
           "G-WHARN buffer usage == WEIGHTS");

    // Weights: quantize into a scratch blob, then memcpy straight into src0->data.
    // This reproduces llama-model-loader.cpp:1584 (file->read_raw(cur->data)) and
    // never calls ggml_backend_tensor_set(), so weights_dirty must handle it.
    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    fill_weights(wf, K, N);
    std::vector<uint8_t> raw(ggml_nbytes(w), 0);
    const size_t qbytes = ggml_quantize_chunk(wtype, wf.data(), raw.data(), 0, N, K, nullptr);
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: quantize size", tname, (long long) M);
    expect(qbytes == raw.size(), label);
    std::memcpy(w->data, raw.data(), raw.size());

    // Activations through the regular API (they are not the subject of G-WHARN).
    std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));
    fill_activations(xf, K, M);
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    const enum ggml_status st = ggml_backend_graph_compute(backend, graph);
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: graph_compute SUCCESS", tname, (long long) M);
    expect(st == GGML_STATUS_SUCCESS, label);

    std::vector<float> got(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

    std::vector<double> ref;
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: ref_mul_mat_fp64", tname, (long long) M);
    expect(xdna_test::ref_mul_mat_fp64(w, x, ref, false), label);

    const xdna_test::ErrorMetrics m = xdna_test::compute_error_metrics(
        ref, xdna_test::to_double_vector(got));
    std::fprintf(stderr, "  [G-WHARN] %-5s M=%2lld  nmse=%.3e  cosine=%.10f  max_abs=%.3e\n",
                 tname, (long long) M, m.nmse, m.cosine, m.max_abs);

    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: NMSE < 1e-4 (got %.3e)", tname, (long long) M, m.nmse);
    expect(m.nmse < 1e-4, label);
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: cosine > 0.9999 (got %.10f)", tname, (long long) M, m.cosine);
    expect(m.cosine > 0.9999, label);
    std::snprintf(label, sizeof(label), "G-WHARN %s M=%lld: all outputs finite", tname, (long long) M);
    expect(xdna_test::all_finite(xdna_test::to_double_vector(got)), label);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void test_g_wharn_weights_usage() {
    std::fprintf(stderr, "\n[test] G-WHARN: WEIGHTS buffer + direct read_raw fill\n");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "G-WHARN XDNA_Host buffer type");
    if (buft == nullptr) {
        return;
    }
    expect(ggml_backend_buft_is_host(buft), "G-WHARN XDNA_Host is_host == true");

    ggml_backend_t backend = ggml_backend_xdna_init(0);
    expect(backend != nullptr, "G-WHARN backend init");
    if (backend == nullptr) {
        return;
    }

    const ggml_type wtypes[] = { GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K };
    const int64_t    K = 256;
    const int64_t    N = 256;

    for (ggml_type wt : wtypes) {
        // M = 1  : HAX decode shape (CPU in-place over XDNA_Host bytes)
        // M = 64 : XGEMM-S / NPU prefill shape
        run_g_wharn_case(backend, buft, wt, K, N, 1);
        run_g_wharn_case(backend, buft, wt, K, N, 64);
    }

    ggml_backend_free(backend);
}

// ============================================================================
// 3. HAX: non-matmul ops inside a mini transformer graph (IGPU mode)
// ============================================================================
struct MiniGraph {
    ggml_tensor * w    = nullptr;
    ggml_tensor * x    = nullptr;
    ggml_tensor * bias = nullptr;
    ggml_tensor * out  = nullptr;
};

MiniGraph build_mini_graph(ggml_context * ctx, int64_t K, int64_t N, int64_t M) {
    MiniGraph g;
    g.w    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    g.x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    g.bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, M);
    ggml_set_name(g.w, "mini.w");
    ggml_set_name(g.x, "mini.x");
    ggml_set_name(g.bias, "mini.bias");

    ggml_tensor * norm = ggml_rms_norm(ctx, g.x, 1e-5f);
    ggml_set_name(norm, "mini.rms_norm");
    ggml_tensor * mm = ggml_mul_mat(ctx, g.w, norm);
    ggml_set_name(mm, "mini.mul_mat");
    ggml_tensor * act = ggml_silu(ctx, mm);
    ggml_set_name(act, "mini.silu");
    g.out = ggml_add(ctx, act, g.bias);
    ggml_set_name(g.out, "mini.out");
    return g;
}

void run_mini_graph_case(ggml_backend_t xdna_backend, ggml_backend_buffer_type_t buft,
                         ggml_backend_t cpu_backend, int64_t M) {
    const int64_t K = 256;
    const int64_t N = 256;
    char label[192];

    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));
    std::vector<float> bf(static_cast<size_t>(N) * static_cast<size_t>(M));
    fill_weights(wf, K, N);
    fill_activations(xf, K, M);
    for (int64_t m = 0; m < M; ++m) {
        for (int64_t n = 0; n < N; ++n) {
            bf[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(n)] =
                0.01f * static_cast<float>((n + 5 * m) % 17 - 8);
        }
    }

    // ---- XDNA_Host run (IGPU: HAX handles RMS_NORM / SILU / ADD in place) --
    ggml_context * ctx_x = make_ctx();
    MiniGraph gx = build_mini_graph(ctx_x, K, N, M);
    ggml_backend_buffer_t buf_x = ggml_backend_alloc_ctx_tensors_from_buft(ctx_x, buft);
    std::snprintf(label, sizeof(label), "HAX M=%lld: XDNA_Host buffer", (long long) M);
    expect(buf_x != nullptr, label);
    if (buf_x == nullptr) {
        ggml_free(ctx_x);
        return;
    }
    ggml_backend_tensor_set(gx.w, wf.data(), 0, wf.size() * sizeof(float));
    ggml_backend_tensor_set(gx.x, xf.data(), 0, xf.size() * sizeof(float));
    ggml_backend_tensor_set(gx.bias, bf.data(), 0, bf.size() * sizeof(float));

    ggml_cgraph * graph_x = ggml_new_graph(ctx_x);
    ggml_build_forward_expand(graph_x, gx.out);

    const enum ggml_status st = ggml_backend_graph_compute(xdna_backend, graph_x);
    std::snprintf(label, sizeof(label), "HAX M=%lld: graph_compute did not abort (SUCCESS)", (long long) M);
    expect(st == GGML_STATUS_SUCCESS, label);

    std::vector<float> got(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
    ggml_backend_tensor_get(gx.out, got.data(), 0, got.size() * sizeof(float));

    // ---- CPU reference: identical graph on a stock ggml-cpu backend --------
    ggml_context * ctx_c = make_ctx();
    MiniGraph gc = build_mini_graph(ctx_c, K, N, M);
    ggml_backend_buffer_t buf_c = ggml_backend_alloc_ctx_tensors(ctx_c, cpu_backend);
    std::snprintf(label, sizeof(label), "HAX M=%lld: CPU buffer", (long long) M);
    expect(buf_c != nullptr, label);
    if (buf_c != nullptr) {
        ggml_backend_tensor_set(gc.w, wf.data(), 0, wf.size() * sizeof(float));
        ggml_backend_tensor_set(gc.x, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(gc.bias, bf.data(), 0, bf.size() * sizeof(float));

        ggml_cgraph * graph_c = ggml_new_graph(ctx_c);
        ggml_build_forward_expand(graph_c, gc.out);
        const enum ggml_status stc = ggml_backend_graph_compute(cpu_backend, graph_c);
        expect(stc == GGML_STATUS_SUCCESS, "HAX: CPU reference graph computed");

        std::vector<float> ref(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
        ggml_backend_tensor_get(gc.out, ref.data(), 0, ref.size() * sizeof(float));

        const xdna_test::ErrorMetrics m = xdna_test::compute_error_metrics(
            xdna_test::to_double_vector(ref), xdna_test::to_double_vector(got));
        std::fprintf(stderr, "  [HAX] M=%2lld  nmse=%.3e  cosine=%.10f  max_abs=%.3e\n",
                     (long long) M, m.nmse, m.cosine, m.max_abs);

        const double nmse_tol = (M < 32) ? 1e-9 : 1e-4;
        std::snprintf(label, sizeof(label), "HAX M=%lld: matches CPU reference (nmse %.3e < %.0e)",
                      (long long) M, m.nmse, nmse_tol);
        expect(m.nmse < nmse_tol, label);
        std::snprintf(label, sizeof(label), "HAX M=%lld: cosine > 0.9999", (long long) M);
        expect(m.cosine > 0.9999, label);

        ggml_backend_buffer_free(buf_c);
    }
    ggml_free(ctx_c);

    ggml_backend_buffer_free(buf_x);
    ggml_free(ctx_x);
}

void test_hax_non_matmul_ops() {
    std::fprintf(stderr, "\n[test] HAX: RMS_NORM -> MUL_MAT -> SILU -> ADD (IGPU)\n");

    set_mode(nullptr); // IGPU => HAX enabled

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "HAX XDNA_Host buffer type");
    if (buft == nullptr) {
        return;
    }

    ggml_backend_t xdna_backend = ggml_backend_xdna_init(0);
    ggml_backend_t cpu_backend  = ggml_backend_cpu_init();
    expect(xdna_backend != nullptr, "HAX xdna backend init");
    expect(cpu_backend != nullptr, "HAX cpu backend init");

    if (xdna_backend != nullptr && cpu_backend != nullptr) {
        ggml_backend_cpu_set_n_threads(cpu_backend, 4);
        // M = 8: pure HAX decode-shaped graph (no NPU dispatch).
        // M = 64: mixed HAX + NPU prefill graph.
        run_mini_graph_case(xdna_backend, buft, cpu_backend, 8);
        run_mini_graph_case(xdna_backend, buft, cpu_backend, 64);
    }

    if (cpu_backend != nullptr) {
        ggml_backend_free(cpu_backend);
    }
    if (xdna_backend != nullptr) {
        ggml_backend_free(xdna_backend);
    }
}

// ============================================================================
// 4. R-9: fault injection + three-strike health latch
// ============================================================================
void run_fault_case(ggml_backend_t backend, ggml_backend_buffer_type_t buft, int iteration) {
    const int64_t K = 256;
    const int64_t N = 256;
    const int64_t M = 64;
    char label[192];

    ggml_context * ctx = make_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    std::snprintf(label, sizeof(label), "R-9 fault %d: buffer allocated", iteration);
    expect(buf != nullptr, label);
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    std::vector<float> xf(static_cast<size_t>(K) * static_cast<size_t>(M));
    fill_weights(wf, K, N);
    fill_activations(xf, K, M);
    std::vector<uint8_t> raw(ggml_nbytes(w), 0);
    ggml_quantize_chunk(GGML_TYPE_Q4_K, wf.data(), raw.data(), 0, N, K, nullptr);
    std::memcpy(w->data, raw.data(), raw.size());
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);

    const enum ggml_status st = ggml_backend_graph_compute(backend, graph);
    std::snprintf(label, sizeof(label), "R-9 fault %d: CPU failover returns SUCCESS", iteration);
    expect(st == GGML_STATUS_SUCCESS, label);

    std::vector<float> got(static_cast<size_t>(N) * static_cast<size_t>(M), 0.0f);
    ggml_backend_tensor_get(y, got.data(), 0, got.size() * sizeof(float));

    std::vector<double> ref;
    std::snprintf(label, sizeof(label), "R-9 fault %d: ref_mul_mat_fp64", iteration);
    expect(xdna_test::ref_mul_mat_fp64(w, x, ref, false), label);

    const xdna_test::ErrorMetrics m = xdna_test::compute_error_metrics(
        ref, xdna_test::to_double_vector(got));
    std::fprintf(stderr, "  [R-9 fault %d] nmse=%.3e cosine=%.10f max_abs=%.3e\n",
                 iteration, m.nmse, m.cosine, m.max_abs);

    // The failover path recomputes the node on ggml-cpu. For quantized weights that
    // kernel quantizes the F32 activations to Q8_K internally, so its distance to the
    // FP64 oracle is ~1e-5 NMSE (same magnitude as the G-WHARN CPU fallback cases).
    // It must still land comfortably inside the G-WHARN accuracy contract.
    std::snprintf(label, sizeof(label), "R-9 fault %d: failover output matches reference (nmse %.3e < 1e-4)", iteration, m.nmse);
    expect(m.nmse < 1e-4, label);
    std::snprintf(label, sizeof(label), "R-9 fault %d: failover cosine > 0.9999 (got %.10f)", iteration, m.cosine);
    expect(m.cosine > 0.9999, label);
    std::snprintf(label, sizeof(label), "R-9 fault %d: failover output finite", iteration);
    expect(xdna_test::all_finite(xdna_test::to_double_vector(got)), label);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

void test_fault_injection_health_latch() {
    std::fprintf(stderr, "\n[test] R-9: fault injection + 3-strike health latch\n");

    set_mode(nullptr); // IGPU so HAX failover is available
    setenv("GGML_XDNA_INJECT_FAULT", "1", 1);
    xdna::XdnaConfig::reload_from_env();
    expect(xdna::XdnaConfig::get().inject_fault, "R-9 GGML_XDNA_INJECT_FAULT is active");

    ggml_backend_xdna_reset_health(0);
    expect(ggml_backend_xdna_get_fault_count(0) == 0, "R-9 fault count reset to 0");
    expect(ggml_backend_xdna_is_healthy(0), "R-9 healthy after reset");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "R-9 XDNA_Host buffer type");
    if (buft == nullptr) {
        unsetenv("GGML_XDNA_INJECT_FAULT");
        xdna::XdnaConfig::reload_from_env();
        return;
    }

    ggml_backend_t backend = ggml_backend_xdna_init(0);
    expect(backend != nullptr, "R-9 backend init");
    if (backend != nullptr) {
        for (int i = 1; i <= 3; ++i) {
            run_fault_case(backend, buft, i);

            char label[128];
            std::snprintf(label, sizeof(label), "R-9 fault count == %d", i);
            expect(ggml_backend_xdna_get_fault_count(0) == static_cast<uint32_t>(i), label);

            if (i < 3) {
                std::snprintf(label, sizeof(label), "R-9 still healthy after fault %d", i);
                expect(ggml_backend_xdna_is_healthy(0), label);
            }
        }

        expect(ggml_backend_xdna_get_fault_count(0) == 3, "R-9 total fault count == 3");
        expect(!ggml_backend_xdna_is_healthy(0), "R-9 unhealthy latched after the 3rd fault");

        ggml_backend_free(backend);
    }

    // Restore the environment for any later test binary re-using the process.
    unsetenv("GGML_XDNA_INJECT_FAULT");
    xdna::XdnaConfig::reload_from_env();
    ggml_backend_xdna_reset_health(0);
    expect(ggml_backend_xdna_is_healthy(0), "R-9 health resets cleanly");
}

// ============================================================================
// 5. R-3: concurrent xdna_sync_buffer_if_dirty() single-sync under contention
// ============================================================================
//
// llama-model-loader fills weights via raw file->read_raw() without set_tensor,
// so `weights_dirty` starts true and several backend instances (ViT + LLM,
// speculative target + draft) can race to sync the same buffer. The
// double-checked `sync_mutex` must let exactly one caller perform the SYNC_BO
// and must clear the flag exactly once for all of them.
void test_concurrent_dirty_sync() {
    std::fprintf(stderr, "\n[test] R-3: concurrent xdna_sync_buffer_if_dirty (4 threads)\n");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "R-3 concurrent XDNA_Host buffer type");
    if (buft == nullptr) {
        return;
    }

    const int64_t K = 256;
    const int64_t N = 256;

    ggml_context * ctx = make_ctx();
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 64);
    ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    expect(buf != nullptr, "R-3 concurrent buffer allocated");
    if (buf == nullptr) {
        ggml_free(ctx);
        return;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    (void) y;

    // Copy the weight bytes straight into the mapped pages, exactly as the loader
    // does, so weights_dirty is still true and no sync has happened yet.
    std::vector<float> wf(static_cast<size_t>(K) * static_cast<size_t>(N));
    fill_weights(wf, K, N);
    std::memcpy(w->data, wf.data(), wf.size() * sizeof(float));

    xdna::XdnaBufferContext * bctx = xdna::xdna_get_buffer_ctx(w, nullptr);
    expect(bctx != nullptr, "R-3 concurrent buffer context resolvable");
    if (bctx == nullptr) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return;
    }

    // Reset to a dirty state for the race (the alloc/set path may have synced).
    bctx->weights_dirty.store(true, std::memory_order_release);
    expect(bctx->weights_dirty.load(std::memory_order_acquire), "R-3 buffer starts dirty");

    constexpr int kThreads = 4;
    std::atomic<int>  ready{0};
    std::atomic<bool> go{false};
    std::atomic<int>  ok_count{0};
    std::atomic<bool> saw_dirty_after_sync{false};

    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&]() {
            ready.fetch_add(1, std::memory_order_acq_rel);
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            // Every thread must observe success.
            if (xdna::xdna_sync_buffer_if_dirty(bctx)) {
                ok_count.fetch_add(1, std::memory_order_acq_rel);
            }
            // The first thread to return after the sync must see a clean buffer.
            if (!bctx->weights_dirty.load(std::memory_order_acquire)) {
                // Fine: the flag is already cleared for at least one observer.
            } else {
                saw_dirty_after_sync.store(true, std::memory_order_release);
            }
        });
    }

    while (ready.load(std::memory_order_acquire) != kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (std::thread & th : threads) {
        th.join();
    }

    expect(ok_count.load() == kThreads, "R-3 every racing thread sync succeeded");
    expect(!bctx->weights_dirty.load(std::memory_order_acquire),
           "R-3 weights_dirty cleared after the race");
    expect(!saw_dirty_after_sync.load(),
           "R-3 dirty flag never observed set by a caller that just returned");

    // A follow-up call must be a cheap no-op that still reports success.
    expect(xdna::xdna_sync_buffer_if_dirty(bctx), "R-3 idempotent re-sync succeeds");
    expect(!bctx->weights_dirty.load(std::memory_order_acquire),
           "R-3 re-sync leaves the buffer clean");

    // Null handling must be safe.
    expect(!xdna::xdna_sync_buffer_if_dirty(nullptr), "R-3 null buffer context returns false");

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// ============================================================================
// 6. FLASH_ATTN_EXT with GGML_XDNA_ENABLE_FA=1 (K4 smoke / fallback)
// ============================================================================
//
// With the FA flag set, supports_op may claim GGML_OP_FLASH_ATTN_EXT for prefill.
// In an environment without xfa_prefill.xclbin the executor must fall back to the
// HAX CPU path seamlessly and still produce numerically correct attention.
void test_flash_attn_fa_flag() {
    std::fprintf(stderr, "\n[test] K4: FLASH_ATTN_EXT with GGML_XDNA_ENABLE_FA=1\n");

    set_mode(nullptr); // IGPU
    setenv("GGML_XDNA_ENABLE_FA", "1", 1);
    xdna::XdnaConfig::reload_from_env();
    expect(xdna::XdnaConfig::get().enable_fa, "K4 GGML_XDNA_ENABLE_FA is active");

    ggml_backend_dev_t dev = xdna_dev0();
    expect(dev != nullptr, "K4 XDNA device is registered");
    if (dev == nullptr) {
        unsetenv("GGML_XDNA_ENABLE_FA");
        xdna::XdnaConfig::reload_from_env();
        return;
    }

    const int64_t D    = 64;
    const int64_t M    = 40;   // >= min_batch prefill
    const int64_t KV    = 40;
    const int64_t H    = 4;
    const int64_t H_kv = 2;
    const int64_t B    = 1;

    ggml_context * ctx = make_ctx();
    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, M, H, B);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KV, H_kv, B);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, KV, H_kv, B);
    ggml_tensor * attn = ggml_flash_attn_ext(ctx, q, k, v, /*mask=*/nullptr,
                                             /*scale=*/1.0f / std::sqrt(static_cast<float>(D)),
                                             /*max_bias=*/0.0f, /*logit_softcap=*/0.0f);

    // supports_op must not be a hard failure (it either claims FA or stays on HAX).
    const bool dev_supports = ggml_backend_dev_supports_op(dev, attn);
    std::fprintf(stderr, "  [K4] supports_op(FLASH_ATTN_EXT) = %d\n", static_cast<int>(dev_supports));
    expect(dev_supports, "K4 FLASH_ATTN_EXT is routed to a backend (NPU or HAX)");

    ggml_backend_buffer_type_t buft = ggml_backend_xdna_host_buffer_type(0);
    expect(buft != nullptr, "K4 XDNA_Host buffer type");
    if (buft != nullptr) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        expect(buf != nullptr, "K4 FA tensors allocated in XDNA_Host");
        if (buf != nullptr) {
            // Populate q / k / v deterministically.
            auto fill = [](ggml_tensor * t, int64_t seed) {
                std::vector<float> d(static_cast<size_t>(ggml_nelements(t)), 0.0f);
                uint64_t s = static_cast<uint64_t>(seed) * 6364136223846793005ull + 1u;
                for (size_t i = 0; i < d.size(); ++i) {
                    s = s * 6364136223846793005ull + 1442695040888963407ull;
                    const int32_t m = static_cast<int32_t>((s >> 33) % 2001) - 1000;
                    d[i] = 0.001f * static_cast<float>(m);
                }
                ggml_backend_tensor_set(t, d.data(), 0, d.size() * sizeof(float));
            };
            fill(q, 7);
            fill(k, 11);
            fill(v, 13);

            ggml_cgraph * graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, attn);

            ggml_backend_t backend = ggml_backend_xdna_init(0);
            expect(backend != nullptr, "K4 xdna backend init");
            if (backend != nullptr) {
                const enum ggml_status st = ggml_backend_graph_compute(backend, graph);
                expect(st == GGML_STATUS_SUCCESS,
                       "K4 FLASH_ATTN_EXT graph_compute SUCCESS (NPU or HAX fallback)");
                ggml_backend_free(backend);
            }

            // Numerical check against the FP64 oracle.
            std::vector<double> ref;
            const double scale = 1.0 / std::sqrt(static_cast<double>(D));
            expect(xdna_test::ref_flash_attn_ext_fp64(q, k, v, nullptr, scale, ref),
                   "K4 ref_flash_attn_ext_fp64 available");

            std::vector<double> got;
            expect(xdna_test::read_flash_attn_ext_fp64(attn, got),
                   "K4 flash attn output readable");

            if (!ref.empty() && !got.empty()) {
                const xdna_test::ErrorMetrics m =
                    xdna_test::compute_error_metrics(ref, got);
                std::fprintf(stderr, "  [K4] FA nmse=%.3e cosine=%.10f max_abs=%.3e\n",
                             m.nmse, m.cosine, m.max_abs);
                char label[192];
                std::snprintf(label, sizeof(label),
                              "K4 FLASH_ATTN_EXT matches FP64 oracle (nmse %.3e <= 5e-4)", m.nmse);
                expect(m.nmse <= xdna_test::kGateNmseFlashAttnExt, label);
                expect(xdna_test::all_finite(got), "K4 FLASH_ATTN_EXT output finite");
            }

            ggml_backend_buffer_free(buf);
        }
    }

    ggml_free(ctx);

    // ---- FA disabled: the flag must gate the claim ----------------------
    unsetenv("GGML_XDNA_ENABLE_FA");
    xdna::XdnaConfig::reload_from_env();
    expect(!xdna::XdnaConfig::get().enable_fa, "K4 GGML_XDNA_ENABLE_FA cleared");
}

} // namespace

int main() {
    std::fprintf(stderr, "=== ggml-xdna: test-xdna-weights-usage ===\n");

    test_g_dev_mode_and_registration();
    test_g_wharn_weights_usage();
    test_hax_non_matmul_ops();
    test_fault_injection_health_latch();
    test_concurrent_dirty_sync();
    test_flash_attn_fa_flag();

    ggml_quantize_free();

    std::fprintf(stderr, "\n=== %d checks, %d failure(s) ===\n", g_checks, g_failures);
    if (g_failures == 0) {
        std::fprintf(stderr, "RESULT: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "RESULT: FAIL\n");
    return 1;
}
